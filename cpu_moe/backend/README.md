# CPU MoE 计算后端

`cpu-moe-compute` 在 vLLM Ascend worker 进程内执行 CPU 专家。Python 导入名为 `kt_kernel`，原生模块为 `kt_kernel.kt_kernel_ext`。当前框架接入支持单卡 DeepSeek V4、W4A8 MXFP4 权重和 clamp 为 10 的 SwiGLU。

## 安装与验证

在目标 Linux 环境准备 C++20 编译器、Python 开发头文件、CMake 3.18 或以上、pkg-config、hwloc 和 libnuma 的开发包。运行时需要对应的共享库。x86-64 计算内核需要 AVX-512F/BW/VL 和 BF16，AArch64 内核使用 FP16、dot product 和 BF16。使用与部署机器兼容的架构、指令集、Python ABI 和系统库构建 wheel。

在仓库根目录执行以下命令。Ascend 的 Python 适配层使用部署环境已有的 PyTorch，原生数值测试可以单独运行。

```bash
python -m pip wheel --no-deps ./cpu_moe/backend -w dist
python -m pip install --no-index --find-links=dist cpu-moe-compute
python cpu_moe/backend/tests/test_nz.py
```

参考启动脚本会从当前 Python 环境导入安装包。使用已有 CMake 构建目录部署时，可继续通过 `KT_BUILD` 指定包含 `kt_kernel/` 的目录。

## 构建 V2 使用的 Ascend wheel

在与 worker 匹配的 Python 3.10+、Torch、torch_npu 和 CANN 环境中加载 CANN 的 set_env.sh，然后从仓库根目录构建。将 SOC_VERSION 设为部署芯片的 AscendC 型号。

```bash
python -m pip install scikit-build-core pybind11
python -m pip wheel --no-build-isolation --no-deps ./cpu_moe/backend -w dist-ascend \
  -Ccmake.define.CPU_MOE_BUILD_ASCEND=ON -Ccmake.define.CPU_MOE_SOC_VERSION="$SOC_VERSION"
python -m pip install --no-deps --force-reinstall dist-ascend/cpu_moe_compute-*.whl
```

这个 wheel 包含 CPU 数值内核、原生派发、流同步扩展和映射内存合并算子。V2 通过 `kt_kernel.ascend.CpuMoeRuntime` 注册专家层。实际计算始终消费框架 router 返回的 ID 和权重。

| cpu_moe 开关 | 行为 |
| --- | --- |
| `lrc_enabled` | 根据每层实际访问历史选择淘汰对象。预测访问不会更新 LRC。 |
| `prefetch_enabled` | 用当前层激活运行下一层 gate 和框架提供的路由函数，hash 路由同时接收 token ID。每次最多预取 `prefetch_max_transfers` 个专家，默认 1。 |
| `diagnostics_enabled` | 记录 CPU 计算、任务生命周期和原生 DMA 时间。正常关闭 worker 时刷出 DMA JSONL，默认目录为 `cpu_moe_diagnostics`，可用 `diagnostics_dir` 修改。 |

这三个开关默认均为 false，只有开启 CPU MoE 才会创建运行时。

## 框架接入

| 阶段 | 接口 | 调用约定 |
| --- | --- | --- |
| 注册权重 | `kt_kernel.utils.nz_mxfp4.NZWeights`、`NZMoEWrapper` | 框架提供最终 NZ 布局的 gate/up、down 权重和 scale。包装对象持有底层 CPU 张量，与 NPU 搬运共享这些字节。 |
| 准备任务 | `kt_kernel_ext.moe.NZMOE.forward_task` | 为指定的路由、输入和输出缓冲区返回原生任务。调用方在计算完成前须保持任务所属对象及缓冲区有效。 |
| 运行与同步 | `kt_kernel_ext.native_dispatch_api()`、`native_cpu_handle()` | 后端的 C++ 派发器从名为 `kt.native_dispatch_api.v1` 的 PyCapsule 取出函数表，核对版本并调用 `submit` 和 `sync`。线程池在本进程中执行任务。 |

函数表定义随包安装到 `kt_kernel/include/kt_dispatch_api.h`。框架的 router 提供专家 ID 和权重，后端负责 CPU/NPU 分工、DMA、CPU 专家计算和结果同步。可从[派发与数值测试](tests/test_nz.py)看到一次完整的注册、提交和复用流程。
