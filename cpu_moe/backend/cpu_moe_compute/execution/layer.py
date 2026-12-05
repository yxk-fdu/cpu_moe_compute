# SPDX-License-Identifier: Apache-2.0
import torch

from cpu_moe_compute.execution.expert_backend import (
    CpuExpertBackend,
    CpuExpertConfig,
)
from cpu_moe_compute.policy.calibration import calibrated_layer_costs
from cpu_moe_compute.policy.cost_model import planner_cost_units


class GraphTransferContext:
    def __init__(self, transfer):
        from cpu_moe_compute.transfer.ready_event import NativeReadyEvent

        self.transfer = transfer
        self.mapping = torch.empty_like(transfer.log2phy, device="cpu", pin_memory=True)
        self.ready = NativeReadyEvent()

    def stage(self, stream):
        self.ready.reset(stream)
        self.mapping.copy_(self.transfer.log2phy, non_blocking=True)


class CpuExpertExecution:
    def __init__(self, runtime, layer_idx, plan, mapping, top_k, hidden_size, intermediate_size):
        from cpu_moe_compute._dispatch import NativeHostPlanner
        from cpu_moe_compute.execution.nz_experts import NZWeights

        affinity = runtime.affinity
        config = runtime.config
        self.native_dma_cpu = affinity.dma_cpu
        self.layer_idx = layer_idx
        self.stream = runtime.stream
        self.plan = plan
        self.log2phy = mapping
        self.prefetch = None
        params = CpuExpertConfig(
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
        self.backend = CpuExpertBackend(params, native_weights=NZWeights(*self.plan.nz_fields))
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
        self.backend._host_transfer = self

    def context(self):
        return GraphTransferContext(self)

    def prepare(self, x, ids, weights):
        valid = (ids >= 0) & (ids < self.log2phy.numel()) & (weights != 0)
        task = self.backend.submit(
            layer_idx=self.layer_idx, hidden_states=x, topk_ids=torch.where(valid, ids, -1), topk_weights=weights
        )
        try:
            task.wait_for_weights()
            if self.prefetch is not None:
                task.prefetch_ready = self.prefetch.submit(x, valid.any(dim=1))
            slots = self.log2phy[ids.long().clamp(0, self.log2phy.numel() - 1)]
            on_device = valid & (slots >= 0)
            return slots.clamp_min(0).to(ids.dtype), torch.where(on_device, weights, 0), task
        except BaseException:
            # The caller only owns the task after the return above.
            task.wait()
            raise
