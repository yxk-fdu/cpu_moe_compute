# CPU MoE

## CPU–NPU 异构执行

Decode 时，已驻留的专家直接在 NPU 上计算。调度器按预计耗时，把缺失专家分给 CPU 直接计算或通过 H2D 搬到 NPU 计算。CPU 和 H2D 共用主机内存中的 NZ 权重，两路可以并行，最后由 NPU 合并输出。

![CPU–NPU 异构 MoE 执行架构](figures/cpu_npu_heterogeneous_academic.svg)

执行流程和缺失专家分配策略见 [共享 NZ 权重的 CPU–NPU MoE 执行](figures/shared-nz-moe.md)。

## Decode 性能

测试使用单卡昇腾 950PR、鲲鹏 950 7592C（32 个计算核）和 DS-V4-Flash 0731，配置为 W4A8、256K 输入 / 1K 输出、DSpark-7。

| **BS** | **关闭 CPU MoE 的 TPOT（ms）** | **开启 CPU MoE 的 TPOT（ms）** | **TPOT 降幅** |
| ---: | ---: | ---: | ---: |
| 1 | 26.55 | **17.35** | 34.7% |
| 4 | 117.60 | **44.47** | 62.2% |

在这组测试中，开启 CPU MoE 后，BS=1 的 TPOT 从 26.55 ms 降至 17.35 ms，BS=4 从 117.60 ms 降至 44.47 ms。CPU 直接计算一部分缺失专家，减少了需要通过 H2D 搬运的权重。

## GSM8K 精度

在昇腾 950 上使用 AISBench 跑完 GSM8K 测试集的 1,319 道题，开启 thinking，客户端并发为 4。

| 配置 | 答对题数 | 准确率 |
| --- | ---: | ---: |
| 单 NPU（TP1），V2 CPU MoE，DSpark（7 个草稿 token） | 1,234 / 1,319 | 93.56% |
| 单独运行的 TP4 参考组 | 1,245 / 1,319 | 94.39% |

TP1 使用 DeepSeek V4 Flash W4A8 MXFP4、框架版本 `97831c7` 和 CPU MoE 0.3.0 原生 wheel，开启 LRC，32 个 CPU 计算线程分别绑定到不同物理核。TP1 的 1,319 条请求全部完成。TP4 为独立参考运行，两组准确率相差 0.83 个百分点。

测试出处见 [vLLM-Ascend PR #23993 的 GSM8K 精度结果](https://github.com/vllm-project/vllm-ascend/pull/23993#gsm8k-accuracy-on-ascend-950)。

## 仓库内容

本仓库分为三个部分：

| 目录 | 内容 |
| --- | --- |
| [cpu_moe/](cpu_moe/) | **CPU计算配套实现**：计算后端、Python运行时和构建脚本。后端可以单独构建和安装。 |
| [部署指南及参考脚本/](部署指南及参考脚本/) | 仅保留[参考启动脚本](部署指南及参考脚本/参考启动脚本.sh)、[脚本设定指南](部署指南及参考脚本/脚本设定指南.md)。 |
| [profile合成指南/](profile合成指南/) | CPU/NPU日志采集、时钟对齐、合成脚本和样例。需要分析profile时使用；[复制agent合成指令](profile合成指南/如何让agent合成profile.md)，默认只下载最终JSON到本地桌面。 |

## 下载什么

CPU 后端支持从源码构建 wheel 并安装到 worker 的 Python 环境，见[后端安装与接口](cpu_moe/backend/README.md)，使用 [V2 参考启动脚本](部署指南及参考脚本/参考启动脚本.sh)，部署配置见 [脚本设定指南](部署指南及参考脚本/脚本设定指南.md)。

## 两个仓库的关系

Model Runner V2 接入见 [vllm-ascend 主线 PR #23993](https://github.com/vllm-project/vllm-ascend/pull/23993)。CPU 关闭时 V2 沿用框架的专家搬运。开启 CPU 后，`cpu_moe/backend` 提供 C++ 派发、专家计算和搬运，并按配置启用 LRC 与诊断。构建 V2 使用的 Ascend wheel 请参照[后端安装与接口](cpu_moe/backend/README.md)。

### 共享 NZ 配对

使用配套的 vLLM 0.30.0、vLLM-Ascend 源码和本仓库源码。为目标架构构建 cpu-moe-compute，确认原生扩展导出 `NZMOE`、派发 ABI 和线程池拓扑预检接口。

加载模型原有的 MXFP4 checkpoint 时，Ascend 生成 NZ 权重和 scale，CPU 后端与 NPU DMA 读取同一批缓冲区。配置 `cpu_moe.enabled=true` 会给所有符合条件的 MoE 层挂上 CPU 后端。计算线程与共享权重使用同一 NUMA 节点。构建和启动流程见 [脚本设定指南](部署指南及参考脚本/脚本设定指南.md)。

模型权重和编译后的运行库另行准备。更新 GitHub 时检查两边源码，有改动的一边同步更新，并记录新的配套版本。
