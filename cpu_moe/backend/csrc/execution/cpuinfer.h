/**
 * @Description  :
 * @Author       : chenht2022
 * @Date         : 2024-07-16 10:43:18
 * @Version      : 1.0.0
 * @LastEditors  : chenht2022
 * @LastEditTime : 2024-08-07 09:47:43
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#pragma once
#include "task_queue.h"
#include "worker_pool.h"

class CPUInfer {
 public:
  explicit CPUInfer(WorkerPoolConfig config) : backend_(config) {}
  ~CPUInfer() { sync(); }

  template <typename Func, typename Obj, typename... Args>
  void enqueue(Func f, Obj* obj, Args... args) {
    queue_.enqueue([=]() { std::invoke(f, *obj, args...); });
  }

  void submit(std::pair<intptr_t, intptr_t> task) {
    // The registered task's first field is the CPUInfer that owns this submission.
    *reinterpret_cast<CPUInfer**>(task.second) = this;
    reinterpret_cast<void (*)(void*)>(task.first)(reinterpret_cast<void*>(task.second));
  }
  void sync(size_t allow_n_pending = 0) { queue_.sync(allow_n_pending); }
  WorkerPool backend_;

 private:
  TaskQueue queue_;
};
