# CPU 计算后端

> **草稿版，未经 Ascend 实卡验证。** 本版用于代码审阅和后续实卡验证。

[backend/](backend/) 是 CPU MoE 计算后端。V2 通过 `cpu_moe_compute.runtime` 注册层，实际路由由框架产生。下面的启动脚本和性能记录对应 [0928 分支](https://github.com/yxk-fdu/vllm-ascend/tree/moe_cpu_compute_v1-on-0928)。

| 路径 | 职责 |
| --- | --- |
| [backend/cpu_moe_compute/runtime.py](backend/cpu_moe_compute/runtime.py) | V2 对接入口及层注册。 |
| [backend/csrc/compute/](backend/csrc/compute/) | NZ 权重上的专家前向、ARM 和 x86 实现。 |
| [backend/csrc/policy/](backend/csrc/policy/) | 专家准入与 LRC 淘汰。 |
| [backend/csrc/transfer/](backend/csrc/transfer/) | 权重 DMA、流同步、结果合并。 |
| [backend/csrc/execution/](backend/csrc/execution/) | CPU 线程池、任务队列、绑核。 |

## 共享 NZ 执行路径

CPU MoE 启用后，Ascend 将最终 NZ 权重和 scale 的 Tensor 所有者交给本目录的 `NZMoEWrapper`。C++ `NZMOE` 和 Ascend 原生 DMA 使用同一批地址。CPU 后端按专家分组并复用重复选中专家的解包结果。此路径使用模型原有权重，按 [共享 NZ 配对说明](../README.md#共享-nz-配对) 编译和配置。

![共享 NZ 的 MoE 执行架构](../figures/shared-nz-moe.png)

[查看可编辑的架构图](../figures/shared-nz-moe.md)。蓝色表示 NPU，绿色表示框架的主机侧调度，紫色表示独立 CPU 计算后端。

CPUInfer 在注册好的输入和输出缓冲区上执行任务。对有 CPU 路由的 token，先准备输入，再用共享 MXFP4 NZ 权重计算 gate/up 投影、DeepSeek V4 SwiGLU 和 down 投影。跳过分配给其他路径的路由，最后按 token 原来的路由顺序累加，写出 BF16 的 CPU 部分结果。

日常维护集中在 [backend/csrc/compute/](backend/csrc/compute/)。

| 文件 | 职责 |
| --- | --- |
| `moe.hpp`、`kernels.hpp`、`numerics.hpp` | 注册和复用任务，分组、投影和归并，以及内核共用的分块接口。 |
| `arm.cpp`、`arm_sve256.cpp` | ARM BF16 基础内核和按能力选择的 SVE256 内核。 |
| `arm_grouped.cpp` | ARM 分组执行，在绑定的 CPU 上安排投影、激活和归并。 |
| `arm_prefetch.hpp` | ARM 计算期间的 L1/L2 缓存预取，作用于 CPU 正在读取的权重和 scale。 |
| `x86.cpp` | x86 AVX-512 BF16 输入准备、权重解码和投影。 |

下一层专家预取、缓存槽淘汰和专家 DMA 都归 vLLM-Ascend 的 offload 管理。CPU 后端只接收已分配的路由。ARM 根据 BF16、SVE2 能力和线程向量长度选择内核，x86 使用 AVX-512 BF16。两种架构读取同一布局的 NZ 权重和 scale。

## 启动

[普通CPU计算.sh](普通CPU计算.sh) 默认使用单卡 BS1，关闭 DSpark 和下一层专家预取。安装[后端 wheel](backend/README.md) 后可以直接启动。使用独立 CMake 构建时，设置 `CPU_MOE_BUILD` 指向共享 NZ 的 Python 包目录，`ASCEND_REPO` 指向配套源码，`MODEL_PATH` 指向原始 MXFP4 模型目录。安装入口和可调参数见 [脚本设定指南](../部署指南及参考脚本/脚本设定指南.md)。
