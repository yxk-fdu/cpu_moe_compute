# 共享 NZ 权重的 CPU–NPU MoE 执行

在 Decode 阶段，路由选中未驻留在 NPU 专家池的专家时，按需加载需要先把权重和量化 scale 从主机 DRAM 搬到 NPU，才能执行该专家。启用 CPU MoE 后，调度器可以把部分缺失专家交给 CPU，直接读取 DRAM 中的权重并计算，只把 BF16 结果交给 NPU 合并。

模型加载时准备的只读 NZ 权重和 scale 同时供 CPU 内核和 H2D DMA 读取。CPU 路径复用这批缓冲区，省去为 CPU 另存一份专家权重的开销。

## 本层异构执行

NPU 完成本层路由后，eager 和图回放通过共享地址发布就绪序号。C++ 派发器读取路由结果和专家槽位映射。已驻留专家走 NPU 路径，缺失专家按预计成本分给 CPU 或 H2D 路径。CPU 计算可与 H2D 搬运重叠。NPU 等待所需的 H2D 权重、scale 和槽位映射就绪后，执行本层分给 NPU 的专家。最后，NPU 的 Combine Kernel 从映射的主机内存读取 CPU 的 BF16 输出，与 NPU 侧输出相加。

图中蓝色表示 NPU 执行，绿色表示主机侧调度与搬运，紫色表示 CPU 计算，灰色表示共享的权重源。

```mermaid
flowchart TB
    route["NPU 本层路由"]
    dispatch["C++ 派发器<br/>读取路由与驻留映射"]
    weights["主机 DRAM<br/>共享只读 NZ 权重与 scale"]
    dma["H2D 按需搬运<br/>权重、scale 和槽位映射"]
    cpu["CPU MoE<br/>ARM 或 x86 专家内核"]
    npu["NPU MoE<br/>已驻留与新加载专家"]
    combine["NPU Combine Kernel<br/>相加得到本层 MoE 输出"]

    route -->|发布就绪序号| dispatch
    dispatch -->|已驻留| npu
    dispatch -->|缺失，分给 NPU| dma
    dispatch -->|缺失，分给 CPU| cpu
    weights -.->|DMA 读取| dma
    weights -.->|CPU 读取| cpu
    dma -->|搬运就绪| npu
    npu --> combine
    cpu -->|映射内存中的 BF16 输出就绪| combine

    classDef device fill:#e6effa,stroke:#456b97,color:#173755;
    classDef host fill:#e4f4ef,stroke:#378172,color:#133f39;
    classDef backend fill:#f1eafa,stroke:#8765a3,color:#3c2555;
    classDef memory fill:#f0f2f5,stroke:#697789,color:#28384a;
    class route,npu,combine device;
    class dispatch,dma host;
    class cpu backend;
    class weights memory;
```

## 缺失专家如何分配

调度器优先考虑把当前步被更多 token 选中的缺失专家搬到 NPU。同一份权重只需搬一次，NPU 就能处理分给该专家的多个 token。选中次数相同时，按历史衰减热度从高到低、专家 ID 从小到大排序。加载优先使用空闲槽位，槽位不足时，从可淘汰的驻留专家中腾出槽位。开启 LRC 时使用 LRC 淘汰顺序，否则按衰减热度优先淘汰低热度专家。

调度器枚举可行的 H2D 搬运数量，比较 CPU 计算与 NPU 路径两个耗时估计的最大值，选取代价最低的分工。CPU 侧计入同一专家处理额外 token 的增量成本，NPU 侧计入固定开销。细节见 [C++ 调度策略](../cpu_moe/backend/csrc/policy/admission.h)。

以参考材料中的单卡昇腾 950PR 和鲲鹏 950 7592C（32 个 CPU 计算核、DDR5-5600）为例，W4A8、BS=1 的 Decode 微基准中，一个专家的权重和 scale 共 12.75 MiB，CPU 计算单 token、单专家的 P50 为 105.23 μs，H2D 搬运一个专家的 P50 为 279.22 μs。假设本层缺失 8 个专家，每个专家只处理一个 token，全部交给 CPU 的简化估算约为 842 μs。若 2 个走 H2D、6 个走 CPU，两路估算分别约为 558 μs 和 631 μs，取较慢的一路约为 631 μs。实际层耗时还包括派发、NPU 计算、同步与合并。

## 可选的跨层专家预取

启用 `prefetch_enabled` 后，第 L 层用当前激活预测第 L+1 层的候选专家。学习式路由使用下一层 gate，哈希路由使用 token ID 对应的专家映射。派发器去重、过滤已驻留专家，按候选被提名的次数与最高路由分数排序，再根据每层预算和可用槽位异步提交 H2D 搬运。预取可与第 L 层 MoE 计算重叠。

第 L+1 层以正式路由结果为准。预取与按需搬运使用同一专家池，预取就绪的权重可以直接复用，仍缺失的专家继续按本层 CPU/H2D 策略分工。

```mermaid
flowchart TB
    predict["第 L 层预测下一层专家"]
    filter["去重、过滤已驻留专家<br/>检查预取预算与槽位"]
    prefetch["异步 H2D<br/>写入第 L+1 层专家池"]
    compute["第 L 层 MoE 计算"]
    route["第 L+1 层正式路由"]
    plan["检查预取就绪与驻留映射"]
    miss["剩余缺失专家<br/>交给 CPU 或按需 H2D"]

    predict --> filter --> prefetch
    predict --> compute --> route --> plan
    prefetch -->|更新专家池驻留状态| plan
    plan -->|权重已就绪| npu["第 L+1 层 NPU 专家计算"]
    plan -->|仍缺失| miss
```

## Decode 实测

参考材料使用单卡昇腾 950PR、鲲鹏 950 7592C（32 个计算核）和 DS-V4-Flash 0731，对比 W4A8、256K 输入 / 1K 输出、DSpark-7 下关闭和开启 CPU MoE 的 TPOT。

| BS | 关闭 CPU MoE | 开启 CPU MoE | TPOT 降幅 |
| ---: | ---: | ---: | ---: |
| 1 | 26.55 ms | 17.35 ms | 34.7% |
| 4 | 547.83 ms | 44.47 ms | 91.9% |

BS=4 的关闭组在 DSpark-7 下因单步 token 数超过阈值触发逐层权重加载，表中差距同时包含加载路径切换的影响。

后端接口、安装和各开关的默认值见 [CPU MoE 计算后端](../cpu_moe/backend/README.md)。
