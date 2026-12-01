# SPDX-License-Identifier: Apache-2.0
"""Native CPU execution over caller-owned resident slots and prepared host weights."""

from functools import lru_cache

import torch

from .cpu_affinity import plan_cpu_moe_affinity
from .cpu_backend.kt_kernel_backend import (
    KtKernelBackendConfig,
    KtKernelCPUExpertBackend,
)
from .cpu_moe_calibration import calibrated_layer_costs
from .host_transfer_policy import planner_cost_units


@lru_cache
def affinity_for_device(config, physical_device):
    return plan_cpu_moe_affinity(config, resolve_physical_npu=lambda: physical_device)


def host_weight_allocator(config, physical_device, allocate_pinned):
    from functools import partial

    from .host_weight_allocator import HostWeightAllocator

    node = affinity_for_device(config, physical_device).host_weight_numa_node
    allocator = HostWeightAllocator(node, allow_policy_fallback=True)
    return partial(allocator.allocate, allocate_pinned)


class NativeWeightPlan:
    """One set of owners and physical addresses for both CPU execution and DMA."""

    def __init__(self, resident, prepared, num_experts, num_slots):
        # Native DMA retains raw destination addresses until its queue is drained.
        self.resident = resident
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.fields = []
        nz = []
        for name, label in (
            ("w13_weight", "w13"),
            ("w2_weight", "w2"),
            ("w13_weight_scale", "w13_weight_scale"),
            ("w2_weight_scale", "w2_weight_scale"),
        ):
            raw = prepared[name]
            dst = resident[name]
            size = raw.expert_bytes
            storage = dst.untyped_storage()
            if dst.storage_offset() or storage.nbytes() < size * self.num_slots:
                raise ValueError(f"Invalid resident storage for {name}")
            sources = []
            views = []
            for expert in range(self.num_experts):
                chunk, row = raw.source_chunk(expert)
                source = chunk[row]
                sources.append(source)
                if name.endswith("_scale"):
                    sample = dst[0]
                    if size != sample.numel() or sample.element_size() != 1:
                        raise ValueError(f"Invalid native scale size for {name}")
                    # The NPU's final strided view indexes the same physical bytes.
                    source = source.as_strided(sample.shape, sample.stride())
                views.append(source)
            destinations = [storage.data_ptr() + i * size for i in range(self.num_slots)]
            self.fields.append((sources, destinations, (size,) * self.num_experts, label))
            nz.append(tuple(views))
        self.nz_fields = tuple(nz)

    def native_dma_table(self):
        return (
            [[s.data_ptr() for s in sources] for sources, _, _, _ in self.fields],
            [dst for _, dst, _, _ in self.fields],
            [sizes[0] for _, _, sizes, _ in self.fields],
            self.num_experts,
            self.num_slots,
        )


class GraphTransferContext:
    def __init__(self, transfer):
        from .cpu_backend.ready_event import NativeReadyEvent

        self.transfer = transfer
        self.mapping = torch.empty_like(transfer.log2phy, device="cpu", pin_memory=True)
        self.ready = NativeReadyEvent()

    def stage(self, stream):
        self.ready.reset(stream)
        self.mapping.copy_(self.transfer.log2phy, non_blocking=True)


class CpuExpertExecution:
    def __init__(self, runtime, layer_idx, plan, mapping, top_k, hidden_size, intermediate_size):
        from kt_kernel.utils.nz_mxfp4 import NZWeights

        from ._dispatch import NativeHostPlanner

        affinity = runtime.affinity
        config = runtime.config
        self.native_dma_cpu = affinity.dma_cpu
        self.layer_idx = layer_idx
        self.stream = runtime.stream
        self.plan = plan
        self.log2phy = mapping
        self.prefetch = None
        params = KtKernelBackendConfig(
            layer_idx=layer_idx,
            num_experts=plan.num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            cpuinfer_threads=sum(map(len, affinity.compute_cpus)),
            threadpool_count=1,
            max_num_tokens=config.max_num_tokens,
            numa_nodes=affinity.numa_nodes,
            compute_cpus=affinity.compute_cpus,
            poll_cpu=affinity.poll_cpu,
            completion_cpu=affinity.completion_cpu,
        )
        self.backend = KtKernelCPUExpertBackend(params, native_weights=NZWeights(*self.plan.nz_fields))
        self.backend._host_transfer = self
        measured = calibrated_layer_costs(runtime.costs, self.backend, plan, self.stream, mapping.device)
        first, extra, copy, fixed = planner_cost_units(config, measured)
        self.native_planner = NativeHostPlanner(
            plan.num_experts,
            plan.num_slots,
            0,  # Each planner owns a single layer of optional LRC history.
            first,
            first + copy,
            config.balance_max_transfers,
            runtime.new_policy(plan.num_experts),
            [0.0] * plan.num_experts,
            fixed,
            extra,
        )

    def context(self):
        return GraphTransferContext(self)

    def prepare(self, x, ids, weights):
        valid = (ids >= 0) & (ids < self.log2phy.numel()) & (weights != 0)
        task = self.backend.submit(
            layer_idx=self.layer_idx, hidden_states=x, topk_ids=torch.where(valid, ids, -1), topk_weights=weights
        )
        task.wait_for_weights()
        if self.prefetch is not None:
            try:
                task.prefetch_ready = self.prefetch.submit(x, valid.any(dim=1))
            except BaseException:
                task.wait()
                raise
        slots = self.log2phy[ids.long().clamp(0, self.log2phy.numel() - 1)]
        on_device = valid & (slots >= 0)
        return slots.clamp_min(0).to(ids.dtype), torch.where(on_device, weights, 0), task


class CpuMoeRuntime:
    """Worker-local owner of the native dispatcher and its registered model layers."""

    def __init__(self, config, device, physical_device):
        try:
            from . import _dispatch  # noqa: F401
        except ImportError as error:
            raise ImportError("CPU MoE V2 requires a backend wheel built with CPU_MOE_BUILD_ASCEND=ON") from error
        self.config = config
        self.affinity = affinity_for_device(config, physical_device)
        self.stream = torch.npu.SyncLaunchStream(device=device)
        self.costs = {}
        self.layers = []

    def new_policy(self, num_experts):
        if not self.config.lrc_enabled:
            return None
        from ._dispatch import Policy

        return Policy(1, num_experts, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)

    def add_layer(self, *, resident, prepared, num_experts, num_slots, mapping, top_k, hidden_size, intermediate_size):
        plan = NativeWeightPlan(resident, prepared, num_experts, num_slots)
        layer = CpuExpertExecution(self, len(self.layers), plan, mapping, top_k, hidden_size, intermediate_size)
        self.layers.append(layer)
        if self.config.diagnostics_enabled and len(self.layers) == 1:
            from .cpu_backend.poll_submission import _WORKER

            _WORKER.start_diagnostics(self.config.diagnostics_dir)
        return layer

    def link_prefetch(self, source, target, gate, select):
        if self.config.prefetch_enabled:
            from .prefetch import NextLayerPrefetch, NextRouter

            predict = NextRouter(gate, select)

            source.prefetch = NextLayerPrefetch(
                target, predict, self.config.prefetch_max_transfers, self.config.max_num_tokens
            )
            return predict

    def validate_graph_capacity(self, count):
        from ._dispatch import NATIVE_CPU_MAX_CHANNELS
        from .cpu_backend.poll_submission import _GRAPH_SLOTS, _WORKER

        used = len(_WORKER.channels)
        for layer in self.layers:
            if layer.backend._poll_sequence_used + count > _GRAPH_SLOTS:
                raise ValueError("CPU MoE capture exceeds the per-layer graph registration capacity")
            used += count + int(layer.backend._eager_submission is None)
            if layer.prefetch is not None:
                used += count + int(layer.prefetch.eager is None)
        if used > NATIVE_CPU_MAX_CHANNELS:
            raise ValueError(f"CPU MoE capture needs {used} channels, limit is {NATIVE_CPU_MAX_CHANNELS}")

    def close(self):
        from .cpu_backend import poll_submission

        if poll_submission._WORKER is not None:
            poll_submission.close(poll_submission._WORKER)
        self.layers.clear()
