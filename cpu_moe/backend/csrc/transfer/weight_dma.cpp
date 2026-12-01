// SPDX-License-Identifier: Apache-2.0
#include "dispatch/dispatcher.h"

void NativeCpuDispatcher::dma(int cpu) {
  try {
    // DMA may intentionally use a separate NUMA node's physical core. The
    // syscall still enforces the actual cgroup/cpuset restrictions.
    bind(cpu, "kt_native_dma", true);
    if (set_context_(context_)) throw std::runtime_error("Cannot set ACL context on DMA thread");
    for (;;) {
      TimedWeightJob item;
      {
        std::unique_lock<std::mutex> lock(weight_mutex_);
        weight_cv_.wait(lock, [&] { return !weights_.empty() || draining_.load(); });
        if (weights_.empty()) break;
        item = std::move(weights_.front()); weights_.pop_front();
      }
      dma_trace_active_.fetch_add(1, std::memory_order_acq_rel);
      const bool timed = !item.job.second.empty() && dma_trace_enabled_.load(std::memory_order_acquire);
      DmaTrace timing{};
      if (timed) timing = {item.job.first, item.task, 0, 0, item.job.second.size(), item.enqueued_ns,
                          clock_ns(CLOCK_MONOTONIC), 0, 0, 0, 0,
                          uint64_t(syscall(SYS_gettid)), clock_ns(CLOCK_THREAD_CPUTIME_ID), 0};
      const Channel& c = *channels_[item.job.first];
      if (timed) { timing[2] = c.layer; timing[3] = c.prefetch; }
      if (!c.dma_bound.load(std::memory_order_acquire))
        throw std::runtime_error("Native DMA channel has no registered byte buffers");
      auto copy = [&](uintptr_t dst, uintptr_t src, size_t bytes) {
        if (timed && !timing[7]) timing[7] = clock_ns(CLOCK_MONOTONIC);
        int error = memcpy_async_(reinterpret_cast<void*>(dst), bytes,
            reinterpret_cast<const void*>(src), bytes, kHostToDevice,
            reinterpret_cast<void*>(dma_stream_));
        if (error) throw std::runtime_error("Native aclrtMemcpyAsync failed: " + std::to_string(error));
      };
      // Preserve per-expert pipelining and FIFO: submit all fields of one
      // expert immediately, then the next. Never synchronize each expert.
      for (const auto& load : item.job.second) {
        if (load.first < 0 || size_t(load.first) >= c.dma_layer->slots ||
            load.second < 0 || size_t(load.second) >= c.dma_layer->experts)
          throw std::runtime_error("Native DMA expert/slot outside registered table");
        for (const auto& field : c.dma_layer->fields) {
          copy(field.destinations[load.first], field.sources[load.second], field.bytes);
          dma_fields_.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (timed) timing[8] = clock_ns(CLOCK_MONOTONIC);
      if (!item.job.second.empty()) copy(c.mapping_device, c.mapping, c.mapping_bytes);
      if (timed) timing[9] = clock_ns(CLOCK_MONOTONIC);
      // This queues the same value-based Torch NPU external-ready protocol
      // after weights, scale and mapping on the very same DMA stream.
      if (record_event_(reinterpret_cast<void*>(c.weight_ready), 1, 0,
                        reinterpret_cast<void*>(dma_stream_)))
        throw std::runtime_error("Native DMA weight-ready publication failed");
      dma_experts_.fetch_add(item.job.second.size(), std::memory_order_relaxed);
      if (!c.prefetch) demand_loads_.fetch_add(item.job.second.size(), std::memory_order_relaxed);
      if (!item.job.second.empty()) dma_jobs_.fetch_add(1, std::memory_order_release);
      if (timed) {
        timing[10] = clock_ns(CLOCK_MONOTONIC); timing[13] = clock_ns(CLOCK_THREAD_CPUTIME_ID);
        size_t index = dma_trace_size_.load(std::memory_order_relaxed);
        if (index < kDmaTraceCapacity) {
          dma_trace_[index] = timing; dma_trace_size_.store(index + 1, std::memory_order_release);
        } else dma_trace_dropped_.fetch_add(1, std::memory_order_relaxed);
      }
      dma_trace_active_.fetch_sub(1, std::memory_order_release);
    }
  } catch (const std::exception& e) { fail(e); }
}
