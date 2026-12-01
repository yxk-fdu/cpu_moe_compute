// Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "compute/moe.hpp"
#include "dispatch/cpu_moe_dispatch_api.h"

namespace py = pybind11;

PYBIND11_MODULE(_kernels, m) {
  m.def("start_compute_trace", [](const std::string& path) {
    auto& writer = kt::cpu_trace::writer();
    if (writer.enabled()) return false;
    if (!writer.open(path)) throw std::runtime_error("Cannot open CPU MoE trace: " + path);
    return true;
  });
  m.def("stop_compute_trace", [] { kt::cpu_trace::writer().close(); });
  m.def("lifecycle_begin", &kt::cpu_trace::begin);
  m.def("set_lifecycle_enabled", &kt::cpu_trace::set_lifecycle_enabled);
  m.def("lifecycle_enabled", &kt::cpu_trace::lifecycle_enabled);
  m.def("native_cpu_handle", [](CPUInfer& cpu) { return reinterpret_cast<uintptr_t>(&cpu); });
  m.def("native_dispatch_api", []() {
    static const CpuMoeDispatchApi api{
      1,
      [](uintptr_t cpu, uintptr_t entry, uintptr_t args) {
        reinterpret_cast<CPUInfer*>(cpu)->submit({intptr_t(entry), intptr_t(args)});
      },
      [](uintptr_t cpu) { reinterpret_cast<CPUInfer*>(cpu)->sync(); },
      &kt::cpu_trace::begin,
      [](uint64_t task, int layer) { kt::cpu_trace::context = {task, layer}; },
      [](const char* phase) { kt::cpu_trace::mark(phase); }
    };
    return py::capsule(const_cast<CpuMoeDispatchApi*>(&api), kCpuMoeDispatchCapsule);
  });

  m.def("lifecycle_set_context", [](uint64_t id,int layer){kt::cpu_trace::context={id,layer};});
  m.def("lifecycle_mark", [](const std::string& phase) {
    // Only literal names are retained by the asynchronous writer.
    if(phase=="completion_wait_enter") {kt::cpu_trace::mark("completion_wait_enter");return;}
    if(phase=="completion_wait_end") {kt::cpu_trace::mark("completion_wait_end");return;}
    if(phase=="h2d_submit_begin") {kt::cpu_trace::mark("h2d_submit_begin");return;}
    if(phase=="h2d_submit_end") {kt::cpu_trace::mark("h2d_submit_end");return;}
    if(phase=="output_ready_recorded") {kt::cpu_trace::mark("output_ready_recorded");return;}
    if(phase=="submit_return")kt::cpu_trace::mark("submit_return");
    else if(phase=="drain_enter")kt::cpu_trace::mark("drain_enter");
    else if(phase=="drain_return")kt::cpu_trace::mark("drain_return");
    else if(phase=="callback_exit")kt::cpu_trace::mark("callback_exit");
  });
  py::class_<WorkerPool>(m, "WorkerPool");
  m.def("resolve_worker_pool_cpus", &resolve_worker_pool_cpus);
  m.def("available_worker_pool_cpus", &available_worker_pool_cpus);
  py::class_<WorkerPoolConfig>(m, "WorkerPoolConfig")
      .def(py::init<>())
      .def_readwrite("subpool_count", &WorkerPoolConfig::subpool_count)
      .def_readwrite("subpool_numa_map", &WorkerPoolConfig::subpool_numa_map)
      .def_readwrite("subpool_thread_count", &WorkerPoolConfig::subpool_thread_count)
      .def_readwrite("subpool_cpus", &WorkerPoolConfig::subpool_cpus);

  py::class_<CPUInfer>(m, "CPUInfer")
      .def(py::init<WorkerPoolConfig>())
      .def("submit", &CPUInfer::submit)
      .def("sync", &CPUInfer::sync, py::arg("allow_n_pending") = 0, py::call_guard<py::gil_scoped_release>())
      .def_readonly("backend_", &CPUInfer::backend_);

  auto moe_module = m.def_submodule("moe");
  py::class_<kt_nz::MoE, std::shared_ptr<kt_nz::MoE>>(moe_module, "NZMOE")
      .def(py::init<WorkerPool&, int, int, int, int, int, std::vector<std::vector<uintptr_t>>>(), py::keep_alive<1, 2>())
      .def("forward_task", &kt_nz::MoE::forward_task)
      .def("weight_pointers", &kt_nz::MoE::weight_pointers);
}
