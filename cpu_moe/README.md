# CPU 计算后端

> **草稿版，未经 Ascend 实卡验证。** 本版用于代码审阅和后续实卡验证。

本目录保存 CPU MoE 后端及配套源码。与 [vllm-ascend 的 CPU分支](https://github.com/yxk-fdu/vllm-ascend/tree/moe_cpu_compute_v1-on-0928) 配套：Ascend 侧负责专家分工、信号、搬运和同步；这里的 kt-kernel / CPUInfer 负责实际 CPU 专家计算。

本版配套的 vLLM-Ascend 提交为 [`da47283`](https://github.com/yxk-fdu/vllm-ascend/commit/da4728379964317c1304a87f1b1a22740e329763)，包含 eager 与图回放共用的 C++ 轮询派发。

| 路径 | 职责 |
| --- | --- |
| [backend/kt_kernel/](backend/kt_kernel/) | 保持框架导入接口，校验并持有共享 NZ 权重和 scale，管理固定地址的输入输出缓冲区。 |
| [backend/runtime/](backend/runtime/) | CPUInfer、任务队列、NUMA 线程池和原生派发 ABI。 |
| [backend/nz/](backend/nz/) | 公共 NZ 前向流程、激活数值规则及 ARM / x86 指令实现。两种架构实现同一个 `simd::prepare/project` 接口。 |
| [backend/bindings.cpp](backend/bindings.cpp) | 导出唯一的专家算子 `moe.NZMOE` 和派发、拓扑、计时接口。 |

## 共享 NZ 执行路径

CPU MoE 启用后，Ascend 将最终 NZ 权重和 scale 的 Tensor 所有者交给本目录的 `NZMoEWrapper`。C++ `NZMOE` 和 Ascend 原生 DMA 使用同一批地址。CPU 后端按专家分组并复用重复选中专家的解包结果。此路径使用模型原有权重，按 [共享 NZ 配对说明](../README.md#共享-nz-配对) 编译和配置。

```text
vLLM-Ascend 最终路由 → C++ 轮询输入就绪 → planner 分工
  ├─ 已驻留专家 ────────────────────→ NPU 计算
  ├─ 需要搬运的专家 → DMA 写入权重、scale 和槽位映射 → NPU 计算
  └─ 留在 CPU 的专家 → CPUInfer → ARM / x86 计算 → BF16 部分结果
                                                ↓
                               NPU 合并两边的路由加权结果
```

CPUInfer 在注册好的输入和输出缓冲区上执行任务。对有 CPU 路由的 token，先准备输入，再用共享 MXFP4 NZ 权重计算 gate/up 投影、DeepSeek V4 SwiGLU 和 down 投影。跳过分配给其他路径的路由，最后按 token 原来的路由顺序累加，写出 BF16 的 CPU 部分结果。

日常维护集中在 [backend/nz/](backend/nz/)。

| 文件 | 职责 |
| --- | --- |
| `moe.hpp`、`kernels.hpp`、`numerics.hpp` | 注册和复用任务，分组、投影和归并，以及内核共用的分块接口。 |
| `arm.cpp`、`arm_sve256.cpp` | ARM BF16 基础内核和按能力选择的 SVE256 内核。 |
| `arm_grouped.cpp` | ARM 分组执行，在绑定的 CPU 上安排投影、激活和归并。 |
| `arm_prefetch.hpp` | ARM 计算期间的 L1/L2 缓存预取，作用于 CPU 正在读取的权重和 scale。 |
| `x86.cpp` | x86 AVX-512 BF16 输入准备、权重解码和投影。 |

下一层专家预取、缓存槽淘汰和专家 DMA 都归 vLLM-Ascend 的 offload 管理。CPU 后端只接收已分配的路由。ARM 根据 BF16、SVE2 能力和线程向量长度选择内核，x86 使用 AVX-512 BF16。两种架构读取同一布局的 NZ 权重和 scale。

## 启动

[普通CPU计算.sh](普通CPU计算.sh) 默认使用单卡 BS1，关闭 DSpark 和下一层专家预取。构建后设置 `KT_BUILD` 指向共享 NZ 的 Python 包目录，`ASCEND_REPO` 指向配套源码，`MODEL_PATH` 指向原始 MXFP4 模型目录。安装入口和可调参数见 [脚本设定指南](../部署指南及参考脚本/脚本设定指南.md)。
