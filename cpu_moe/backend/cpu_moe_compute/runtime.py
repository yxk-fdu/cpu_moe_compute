# SPDX-License-Identifier: Apache-2.0
"""Native CPU execution over caller-owned resident slots and prepared host weights."""

from functools import lru_cache

import torch

from cpu_moe_compute.execution.layer import CpuExpertExecution
from cpu_moe_compute.placement.affinity import plan_cpu_moe_affinity
from cpu_moe_compute.transfer.weights import NativeWeightPlan


@lru_cache
def affinity_for_device(config, physical_device):
    return plan_cpu_moe_affinity(config, resolve_physical_npu=lambda: physical_device)


def host_weight_allocator(config, physical_device, allocate_pinned):
    from functools import partial

    from cpu_moe_compute.placement.host_memory import HostWeightAllocator

    node = affinity_for_device(config, physical_device).host_weight_numa_node
    allocator = HostWeightAllocator(node, allow_policy_fallback=True)
    return partial(allocator.allocate, allocate_pinned)


class CpuMoeRuntime:
    """Worker-local owner of the native dispatcher and its registered model layers."""

    def __init__(self, config, device, physical_device):
        try:
            from cpu_moe_compute import _dispatch  # noqa: F401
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
        from cpu_moe_compute._dispatch import Policy

        return Policy(1, num_experts, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)

    def add_layer(self, *, resident, prepared, num_experts, num_slots, mapping, top_k, hidden_size, intermediate_size):
        plan = NativeWeightPlan(resident, prepared, num_experts, num_slots)
        layer = CpuExpertExecution(self, len(self.layers), plan, mapping, top_k, hidden_size, intermediate_size)
        self.layers.append(layer)
        if self.config.diagnostics_enabled and len(self.layers) == 1:
            from cpu_moe_compute.dispatch.poll_submission import _WORKER

            _WORKER.start_diagnostics(self.config.diagnostics_dir)
        return layer

    def link_prefetch(self, source, target, gate, select):
        if self.config.prefetch_enabled:
            from cpu_moe_compute.policy.prefetch import NextLayerPrefetch, NextRouter

            predict = NextRouter(gate, select)

            source.prefetch = NextLayerPrefetch(
                target, predict, self.config.prefetch_max_transfers, self.config.max_num_tokens
            )
            return predict

    def validate_graph_capacity(self, count):
        from cpu_moe_compute._dispatch import NATIVE_CPU_MAX_CHANNELS
        from cpu_moe_compute.dispatch.poll_submission import _GRAPH_SLOTS, _WORKER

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
        from cpu_moe_compute.dispatch import poll_submission

        if poll_submission._WORKER is not None:
            poll_submission.close(poll_submission._WORKER)
        self.layers.clear()
