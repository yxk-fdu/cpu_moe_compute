# CPU/NPU MoE interface

For single-card shared-NZ expert offload, supplying the `cpu_moe` configuration
enables hybrid execution. Set `cpu_moe.enabled=false` or omit the block to use
ordinary vLLM-Ascend paging.

1. vLLM-Ascend stages hidden states, selected logical expert IDs, route weights
   and the current slot mapping. Eager and graph replay signal input readiness
   to the same C++ dispatcher.
2. The planner protects resident routed experts, chooses which missing experts
   to upload and assigns the remaining valid routes to CPUInfer. The CPU kernel
   consumes the masked routes and shared NZ weights on ARM or x86.
3. The NPU waits for weight DMA and the updated mapping before running its
   expert operator. Combine joins the CPU result and adds both contributions.

The framework owns planning and expert movement. The CPU kernel returns
route-weighted, token-major output. See the
[matching framework implementation](https://github.com/yxk-fdu/vllm-ascend/blob/3723a87b3931dd12ead849f97a3fee72ee74ff07/vllm_ascend/expert_offload/hybrid_executor.py)
and [configuration and execution details](https://github.com/yxk-fdu/vllm-ascend/blob/3723a87b3931dd12ead849f97a3fee72ee74ff07/docs/host_hybrid_cpu_lrc_dma.md).
