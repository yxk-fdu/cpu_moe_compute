# 共享 NZ 权重的 MoE 执行架构

蓝色为 NPU 路径，绿色为 vLLM-Ascend 的主机侧调度，紫色为独立 CPU 计算后端。CPU 和 DMA 共用只读 NZ 源地址。启用可选的下一层专家预取时，框架也通过 DMA 搬运，LRC 参与槽位选择。

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Microsoft YaHei, Arial, sans-serif","fontSize":"16px","lineColor":"#42566c","edgeLabelBackground":"#ffffff","primaryTextColor":"#172d43"},"flowchart":{"htmlLabels":true,"nodeSpacing":34,"rankSpacing":31,"curve":"linear","padding":12,"wrappingWidth":290}}}%%
flowchart TB
    route["NPU 完成路由、剪枝和替换"]
    poll["eager／图回放发布就绪序号<br/>C++ 轮询共享地址"]
    plan["CPU planner 按驻留映射分工"]
    route --> poll --> plan
    plan -->|已驻留| npu["NPU 执行本层专家"]
    plan -->|缺失，搬到 NPU| dma["框架 C++ DMA<br/>权重、scale、槽位映射"]
    dma -->|权重就绪| npu
    plan -->|缺失，留在 CPU| kernels["CPU 专家计算<br/>ARM 或 x86 内核"]
    npu --> merge["NPU 合并 → 下一层"]
    kernels -->|BF16 输出就绪| merge
    classDef device fill:#e6effa,stroke:#456b97,color:#173755,stroke-width:1.6px;
    classDef host fill:#e4f4ef,stroke:#378172,color:#133f39,stroke-width:1.6px;
    classDef backend fill:#f1eafa,stroke:#8765a3,color:#3c2555,stroke-width:1.6px;
    class route,npu,merge device;
    class poll,plan,dma host;
    class kernels backend;
    linkStyle default stroke:#42566c,stroke-width:1.8px;
```
