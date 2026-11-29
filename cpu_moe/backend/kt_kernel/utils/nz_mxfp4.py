"""Borrow the offload manager's final NZ bytes; never load or repack weights."""
from dataclasses import dataclass

import torch

from ..experts_base import KExpertsCPUBuffer
from .. import kt_kernel_ext


@dataclass(frozen=True)
class NZWeights:
    w13: tuple
    w2: tuple
    scale13: tuple
    scale2: tuple

    @property
    def fields(self):
        return (self.w13, self.w2, self.scale13, self.scale2)

    def validate(self, experts, hidden, intermediate):
        if hidden % 32 or intermediate % 32:
            raise ValueError("NZ MXFP4 dimensions must be divisible by 32")
        sizes = (hidden * intermediate, hidden * intermediate // 2,
                 2 * intermediate * hidden // 32, hidden * intermediate // 32)
        for field, size in zip(self.fields, sizes):
            if len(field) != experts:
                raise ValueError("NZ expert source count mismatch")
            for tensor in field:
                if tensor.device.type != "cpu" or tensor.dtype != torch.uint8 or tensor.numel() != size:
                    raise ValueError("NZ backend requires equal-sized borrowed CPU uint8 sources")
                if tensor.storage_offset() + size > tensor.untyped_storage().nbytes():
                    raise ValueError("NZ source is outside its backing storage")
        # The logical scale view is [G/2,N,2], backed by row-major [N,G].
        # Reject a separately packed contiguous scale slab: its byte indexing differs.
        for field, n, groups in ((self.scale13, 2 * intermediate, hidden // 32),
                                  (self.scale2, hidden, intermediate // 32)):
            for tensor in field:
                if tuple(tensor.shape) != (groups // 2, n, 2) or tuple(tensor.stride()) != (2, groups, 1):
                    raise ValueError("NZ CPU requires the single final-stride scale buffer")
                if bool((tensor == 255).any()):
                    raise ValueError("Reserved E8M0 scale 255 in NZ source")
        return self

    def pointers(self):
        return [[tensor.data_ptr() for tensor in field] for field in self.fields]


class NZMoEWrapper:
    _cpu_infer_instance = None
    _cpu_infer_config = None

    def __init__(self, *, native_weights, layer_idx, num_experts, num_experts_per_tok,
                 hidden_size, moe_intermediate_size, cpuinfer_threads, threadpool_count,
                 chunked_prefill_size, numa_nodes=None, compute_cpus=(), weight_path="",
                 gpu_experts_mask=None, cpu_save=False, max_deferred_experts_per_token=0):
        if weight_path or cpu_save or gpu_experts_mask is not None or max_deferred_experts_per_token:
            raise ValueError("NZ requires shared weight buffers and finalized CPU routes")
        if threadpool_count != 1:
            raise ValueError("NZ requires one NUMA pool")
        self.native_weights = native_weights.validate(num_experts, hidden_size, moe_intermediate_size)
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.chunked_prefill_size = chunked_prefill_size
        self.max_deferred_experts_per_token = 0
        self.cpu_infer = self._get_cpu_infer(cpuinfer_threads, threadpool_count, numa_nodes, compute_cpus)
        self.moe = None

    @classmethod
    def _get_cpu_infer(
        cls,
        cpuinfer_threads: int,
        threadpool_count: int,
        numa_nodes=None,
        compute_cpus=(),
    ):
        """
        Get or create the CPUInfer singleton instance.

        Args:
            cpuinfer_threads: Total number of CPU inference threads
            threadpool_count: Number of NUMA subpools (TP count)
            numa_nodes: Explicit list of NUMA node IDs. If None, defaults to sequential.

        Returns:
            CPUInfer singleton instance
        """
        if threadpool_count <= 0 or cpuinfer_threads < threadpool_count:
            raise ValueError("CPUInfer needs at least one thread per NUMA subpool")
        subpool_numa_map = tuple(range(threadpool_count)) if numa_nodes is None else tuple(numa_nodes)
        if len(subpool_numa_map) != threadpool_count:
            raise ValueError(f"numa_nodes length ({len(subpool_numa_map)}) must match threadpool_count ({threadpool_count})")
        threads, extra = divmod(cpuinfer_threads, threadpool_count)
        subpool_thread_count = tuple(threads + (i < extra) for i in range(threadpool_count))
        compute_cpus = tuple(tuple(pool) for pool in compute_cpus)
        config = (subpool_numa_map, subpool_thread_count, compute_cpus)

        if cls._cpu_infer_instance is not None:
            if config != cls._cpu_infer_config:
                raise ValueError(
                    f"CPUInfer already uses NUMA nodes, thread counts and placement {cls._cpu_infer_config}; "
                    f"requested {config}"
                )
            return cls._cpu_infer_instance

        worker_config = kt_kernel_ext.WorkerPoolConfig()
        worker_config.subpool_count = threadpool_count
        worker_config.subpool_numa_map = list(subpool_numa_map)
        worker_config.subpool_thread_count = list(subpool_thread_count)
        if compute_cpus:
            worker_config.subpool_cpus = [list(pool) for pool in compute_cpus]
        cls._cpu_infer_instance = kt_kernel_ext.CPUInfer(worker_config)
        cls._cpu_infer_config = config
        return cls._cpu_infer_instance

    def load_weights(self, physical_to_logical_map_cpu=None):
        if self.moe is not None:
            raise RuntimeError("NZ weights are immutable after registration")
        if physical_to_logical_map_cpu is not None:
            expected = torch.arange(self.num_experts, dtype=torch.int32)
            if not torch.equal(physical_to_logical_map_cpu, expected):
                raise ValueError("NZ CPU requires logical expert order")
        self.moe = kt_kernel_ext.moe.NZMOE(
            self.cpu_infer.backend_, self.layer_idx, self.hidden_size, self.moe_intermediate_size,
            self.num_experts_per_tok, self.chunked_prefill_size, self.native_weights.pointers())
        if self.moe.weight_pointers() != self.native_weights.pointers():
            raise RuntimeError("NZ CPU is not borrowing the DMA source bytes")
        print(f"[CPU-NZ] layer={self.layer_idx} experts={self.num_experts} "
              "layout=MXFP4_NZ shared_dma_sources=True weight_copies=0 "
              "dispatch=CPP_FLAG compute=CPP result=CPP_EVENT_MAPPED_HOST", flush=True)

    @staticmethod
    def set_capture_batch_sizes(sizes):
        KExpertsCPUBuffer.capture_bs = list(sizes)

    def _buffers(self, hidden):
        return KExpertsCPUBuffer.get_buffer(hidden.view(-1, hidden.shape[-1]), self.num_experts_per_tok)

    def copy_inputs_to_cpu_buffers(self, hidden, ids, weights):
        inputs, routes, _, scores, _, _, _ = self._buffers(hidden)
        slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        inputs[slot].copy_(hidden.view_as(inputs[slot]), non_blocking=True)
        routes[slot].copy_(ids.to(torch.long), non_blocking=True)
        scores[slot].copy_(weights.float(), non_blocking=True)

    def get_forward_output_buffers(self, hidden):
        buffers = self._buffers(hidden)
        slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        return buffers[4][slot], buffers[6][slot]

    def forward_on_pinned_buffers(self, hidden, cuda_stream=None):
        inputs, ids, _, scores, outputs, counts, _ = self._buffers(hidden)
        slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        task = self.moe.forward_task(counts[slot].data_ptr(), self.num_experts_per_tok,
                                     ids[slot].data_ptr(), scores[slot].data_ptr(),
                                     inputs[slot].data_ptr(), outputs[slot].data_ptr(), False)
        self.cpu_infer.submit(task)

    def drain_pinned_forward(self):
        self.cpu_infer.sync()

    def submit_forward(self, hidden, ids, weights, cuda_stream=None):
        # Direct callers have no readiness flag. Wait for their D2H copies.
        self.copy_inputs_to_cpu_buffers(hidden, ids, weights)
        if hidden.device.type != "cpu":
            getattr(torch, hidden.device.type).current_stream(hidden.device).synchronize()
        self.forward_on_pinned_buffers(hidden)

    def sync_forward(self, hidden, cuda_stream=None):
        self.drain_pinned_forward()
        host, device = self.get_forward_output_buffers(hidden)
        device.copy_(host, non_blocking=True)
        return device
