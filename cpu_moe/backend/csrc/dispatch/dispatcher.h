// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cpu_moe_dispatch_api.h"
#include "transfer/dma.h"
#include "policy/admission.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <thread>
#include <time.h>
#include <map>
#include <sys/syscall.h>
#include <unistd.h>

class NativeCpuDispatcher {
public:
  static constexpr unsigned kMaxChannels = 4096;

private:
  struct Channel {
    uint32_t* flag; uint32_t seen = 0;
    bool prefetch = false; Id prefetch_cap = 0;
    Id dependency = -1;
    const uint32_t* demand_generation = nullptr;
    const int32_t* active_rows = nullptr;
    uintptr_t cpu, entry, args, ids, weights, mapping, ready, weight_ready;
    Id tokens, topk, layer; int id_size, map_size;
    std::shared_ptr<NativeHostPlanner> planner;
    std::shared_ptr<const NativeDmaLayer> dma_layer;
    std::atomic<bool> dma_bound{false};
    uintptr_t mapping_device = 0; size_t mapping_bytes = 0;
  };
  struct Completion { Channel* channel; uint64_t task; };
  using WeightJob = std::pair<unsigned, std::vector<std::pair<Id, Id>>>;
  const CpuMoeDispatchApi* api_ = nullptr;
  std::array<std::unique_ptr<Channel>, kMaxChannels> channels_;
  std::atomic<unsigned> count_{0};
  std::atomic<bool> alive_{true};
  std::atomic<uint64_t> submitted_{0}, completed_{0}, prefetched_{0}, prefetch_loads_{0};
  std::mutex registration_, completion_mutex_, weight_mutex_;
  std::condition_variable completion_cv_, weight_cv_;
  std::deque<Completion> completions_;
  struct TimedWeightJob { WeightJob job; uint64_t task, enqueued_ns; };
  std::deque<TimedWeightJob> weights_;
  std::thread poll_, completion_, dma_;
  std::array<std::shared_ptr<const NativeDmaLayer>, kMaxChannels> dma_layers_;
  unsigned dma_layer_count_ = 0;
  std::atomic<bool> native_dma_{false}, draining_{false};
  std::atomic<uint64_t> dma_jobs_{0}, dma_experts_{0}, dma_fields_{0};
  std::atomic<uint64_t> demand_calls_{0}, demand_loads_{0};
  uintptr_t dma_stream_ = 0;
  int (*memcpy_async_)(void*, size_t, const void*, size_t, int, void*) = nullptr;
  int (*synchronize_stream_)(void*) = nullptr;
  std::mutex close_mutex_;
  bool closed_ = false;
  static constexpr int kHostToDevice = 1;
  static constexpr size_t kDmaTraceCapacity = 4096;
  using DmaTrace = std::array<uint64_t, 14>;
  std::array<DmaTrace, kDmaTraceCapacity> dma_trace_{};
  std::atomic<bool> dma_trace_enabled_{false};
  std::atomic<size_t> dma_trace_size_{0}, dma_trace_active_{0}, dma_trace_dropped_{0};
  std::mutex dma_trace_control_;
  void* acl_lib_ = nullptr; void* context_ = nullptr; uintptr_t stream_, weight_stream_;
  int (*set_context_)(void*) = nullptr;
  // Torch NPU 2.10 ExternalEvent is a 32-byte device value, not an aclrtEvent.
  // Publish 1 using the same aclrtValueWrite protocol as Event.record().
  int (*record_event_)(void*, uint64_t, uint32_t, void*) = nullptr;

  static void bind(int cpu, const char* name, bool explicit_dma_core = false) {
    cpu_set_t allowed; CPU_ZERO(&allowed);
    if (cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof(allowed), &allowed) || (!explicit_dma_core && !CPU_ISSET(cpu, &allowed)))
      throw std::runtime_error("Native dispatcher CPU is outside inherited affinity");
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) throw std::runtime_error("Native dispatcher affinity failed");
    pthread_setname_np(pthread_self(), name);
  }
  [[noreturn]] static void fail(const std::exception& e) {
    std::fprintf(stderr, "Native CPU MoE dispatcher failed: %s\n", e.what());
    // Never release an NPU consumer with stale pinned output.
    std::abort();
  }
  static const char* demand_transfer_phase(size_t count) {
    // Trace records retain the phase pointer until asynchronous flush.
    static const auto names = [] {
      std::array<std::string, kMaxChannels + 1> result;
      for (size_t i = 0; i < result.size(); ++i) result[i] = "demand_transfers_" + std::to_string(i);
      return result;
    }();
    return count < names.size() ? names[count].c_str() : "demand_transfers_unknown";
  }
  static uint64_t clock_ns(clockid_t clock) {
    timespec t; clock_gettime(clock, &t);
    return uint64_t(t.tv_sec) * 1000000000ULL + t.tv_nsec;
  }
  void queue_weight(unsigned index, std::vector<std::pair<Id, Id>> loads, uint64_t task) {
    if (!native_dma_.load(std::memory_order_acquire))
      throw std::runtime_error("Expert transfer requires a configured native DMA worker");
    { std::lock_guard<std::mutex> l(weight_mutex_);
      weights_.push_back({{index, std::move(loads)}, task, clock_ns(CLOCK_MONOTONIC)}); }
    weight_cv_.notify_one();
  }
  void poll(int cpu) {
    try {
      bind(cpu, "kt_native_poll");
      if (set_context_(context_)) throw std::runtime_error("Cannot set ACL context on input thread");
      while (alive_.load(std::memory_order_acquire)) {
        unsigned n = count_.load(std::memory_order_acquire);
        // Demand notifications take priority over speculative planning.
        for (int pass = 0; pass < 2; ++pass) for (unsigned i = 0; i < n; ++i) {
          Channel& c = *channels_[i];
          if (int(c.prefetch) != pass) continue;
          uint32_t generation = __atomic_load_n(c.flag, __ATOMIC_ACQUIRE);
          if (generation == c.seen) continue;
          if (generation != uint32_t(c.seen + 1)) throw std::runtime_error("NPU input sequence skipped");
          // Captured pairs advance together. Optional predictions can skip
          // demands and publish their actual prerequisite before their flag.
          if (c.prefetch && c.dependency >= 0) {
            const uint32_t admitted = channels_[c.dependency]->seen;
            if (c.demand_generation) {
              const uint32_t expected = __atomic_load_n(c.demand_generation, __ATOMIC_ACQUIRE);
              if (int32_t(admitted - expected) < 0) continue;
            } else if (admitted != generation) continue;
          }
          c.seen = generation;
          if (c.prefetch) {
            auto loads = c.planner->prepare_prefetch(c.ids, c.weights, c.mapping,
                c.tokens, c.topk, c.id_size, c.map_size, c.prefetch_cap);
            prefetched_.fetch_add(1, std::memory_order_relaxed);
            prefetch_loads_.fetch_add(loads.size(), std::memory_order_relaxed);
            if (loads.empty()) {
              if (record_event_(reinterpret_cast<void*>(c.weight_ready), 1, 0,
                                reinterpret_cast<void*>(weight_stream_)))
                throw std::runtime_error("Native prefetch-ready record failed");
            } else {
              queue_weight(i, std::move(loads), 0);
            }
            continue;
          }
          // The historical callback_enter marker now means native input observed.
          // Begin before admission so the full CPU startup path is measurable.
          uint64_t task = api_->begin(c.layer);
          const Id rows = c.active_rows ? *c.active_rows : c.tokens;
          if (rows < 0 || rows > c.tokens) throw std::runtime_error("Invalid eager CPU MoE batch size");
          std::vector<std::pair<Id, Id>> loads;
          if (rows) loads = c.planner->prepare(c.ids, c.weights, c.mapping, rows, c.topk, c.id_size, c.map_size);
          demand_calls_.fetch_add(1, std::memory_order_relaxed);
          if (task) api_->mark(demand_transfer_phase(loads.size()));
          api_->mark("admission_end");
          api_->submit(c.cpu, c.entry, c.args);
          api_->mark("submit_return");
          submitted_.fetch_add(1, std::memory_order_relaxed);
          { std::lock_guard<std::mutex> l(completion_mutex_); completions_.push_back({&c, task}); }
          completion_cv_.notify_one();
          api_->mark("completion_enqueued");
          // No admission means the device mapping is unchanged: no Python,
          // no redundant mapping copy, and no dependency on CPU completion.
          if (loads.empty()) {
            if (record_event_(reinterpret_cast<void*>(c.weight_ready), 1, 0, reinterpret_cast<void*>(weight_stream_)))
              throw std::runtime_error("Native weight-ready record failed");
            api_->mark("dma_ready_recorded");
          } else {
            queue_weight(i, std::move(loads), task);
          }
        }
#if defined(__x86_64__) || defined(__i386__)
        asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
      }
    } catch (const std::exception& e) { fail(e); }
  }
  void dma(int cpu);
  void complete(int cpu) {
    try {
      bind(cpu, "kt_native_done");
      if (set_context_(context_)) throw std::runtime_error("Cannot set ACL context on completion thread");
      for (;;) {
        Completion item;
        {
          std::unique_lock<std::mutex> l(completion_mutex_);
          completion_cv_.wait(l, [&] { return !completions_.empty() || draining_.load(); });
          if (completions_.empty()) break;
          item = completions_.front(); completions_.pop_front();
        }
        Channel& c = *item.channel;
        api_->context(item.task, c.layer);
        api_->mark("completion_wait_enter");
        api_->sync(c.cpu);
        api_->mark("completion_wait_end");
        if (record_event_(reinterpret_cast<void*>(c.ready), 1, 0, reinterpret_cast<void*>(stream_)))
          throw std::runtime_error("Native ACL external output-ready record failed");
        api_->mark("output_ready_recorded");
        completed_.fetch_add(1, std::memory_order_release);
      }
    } catch (const std::exception& e) { fail(e); }
  }
 public:
  NativeCpuDispatcher(py::object api, uintptr_t stream, uintptr_t weight_stream, int poll_cpu, int completion_cpu) : stream_(stream), weight_stream_(weight_stream) {
#if !defined(__x86_64__) && !defined(__aarch64__)
    throw std::runtime_error("Native NPU-to-CPU dispatch requires x86-64 or AArch64");
#endif
    if (!PyCapsule_IsValid(api.ptr(), kCpuMoeDispatchCapsule))
      throw std::invalid_argument("Expected cpu_moe_compute native dispatch capsule");
    api_ = static_cast<const CpuMoeDispatchApi*>(PyCapsule_GetPointer(api.ptr(), kCpuMoeDispatchCapsule));
    if (!api_ || api_->version != 1 || !api_->submit || !api_->sync || !api_->begin || !api_->context || !api_->mark)
      throw std::invalid_argument("cpu-moe-compute native dispatch API mismatch");
    acl_lib_ = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    if (!acl_lib_) throw std::runtime_error("Cannot load libascendcl.so");
    auto get = reinterpret_cast<int (*)(void**)>(dlsym(acl_lib_, "aclrtGetCurrentContext"));
    set_context_ = reinterpret_cast<int (*)(void*)>(dlsym(acl_lib_, "aclrtSetCurrentContext"));
    record_event_ = reinterpret_cast<int (*)(void*, uint64_t, uint32_t, void*)>(dlsym(acl_lib_, "aclrtValueWrite"));
    if (!get || !set_context_ || !record_event_ || !stream || !weight_stream || get(&context_) || !context_)
      throw std::runtime_error("Native dispatcher requires an initialized ACL context and value-based external events");
    demand_transfer_phase(0);  // Allocate stable trace labels before monitoring starts.
    poll_ = std::thread([this, poll_cpu] { poll(poll_cpu); });
    completion_ = std::thread([this, completion_cpu] { complete(completion_cpu); });
  }
  ~NativeCpuDispatcher() {
    try { close(); } catch (const std::exception& e) { fail(e); }
    if (acl_lib_) dlclose(acl_lib_);
  }
  void configure_dma(int cpu, uintptr_t stream) {
    std::lock_guard<std::mutex> lock(registration_);
    if (!stream || cpu < 0 || cpu >= CPU_SETSIZE || count_.load() || native_dma_.load() || !alive_.load())
      throw std::invalid_argument("Configure native DMA before channel registration");
    memcpy_async_ = reinterpret_cast<decltype(memcpy_async_)>(dlsym(acl_lib_, "aclrtMemcpyAsync"));
    synchronize_stream_ = reinterpret_cast<decltype(synchronize_stream_)>(dlsym(acl_lib_, "aclrtSynchronizeStream"));
    if (!memcpy_async_ || !synchronize_stream_)
      throw std::runtime_error("CANN asynchronous memcpy/stream synchronization API unavailable");
    dma_stream_ = stream;
    native_dma_.store(true, std::memory_order_release);
    dma_ = std::thread([this, cpu] { dma(cpu); });
  }
  unsigned add_dma_layer(std::vector<std::vector<uintptr_t>> sources,
                         std::vector<std::vector<uintptr_t>> destinations,
                         std::vector<size_t> bytes, size_t experts, size_t slots) {
    auto layer = std::make_shared<NativeDmaLayer>(std::move(sources), std::move(destinations),
                                                std::move(bytes), experts, slots);
    std::lock_guard<std::mutex> lock(registration_);
    if (!native_dma_.load() || !alive_.load() || dma_layer_count_ == kMaxChannels)
      throw std::runtime_error("Native DMA layer registration is closed/full");
    unsigned index = dma_layer_count_++;
    dma_layers_[index] = std::move(layer); return index;
  }
  void bind_dma_channel(unsigned channel, unsigned layer, uintptr_t mapping_device, size_t bytes) {
    std::lock_guard<std::mutex> lock(registration_);
    if (!alive_.load() || !native_dma_.load() || channel >= count_.load() || layer >= dma_layer_count_ ||
        !mapping_device || bytes != dma_layers_[layer]->experts * channels_[channel]->map_size ||
        dma_layers_[layer]->experts != size_t(channels_[channel]->planner->experts()) ||
        dma_layers_[layer]->slots != size_t(channels_[channel]->planner->slots()))
      throw std::invalid_argument("Invalid native DMA channel mapping");
    auto& c = *channels_[channel];
    if (c.dma_layer) throw std::invalid_argument("Native DMA channel already bound");
    c.mapping_device = mapping_device; c.mapping_bytes = bytes; c.dma_layer = dma_layers_[layer];
    c.dma_bound.store(true, std::memory_order_release);
  }
  void set_dma_capture(bool enabled) {
    std::lock_guard<std::mutex> lock(dma_trace_control_);
    dma_trace_enabled_.store(false, std::memory_order_release);
    while (dma_trace_active_.load(std::memory_order_acquire)) std::this_thread::yield();
    if (enabled) {
      dma_trace_size_.store(0); dma_trace_dropped_.store(0);
      dma_trace_enabled_.store(true, std::memory_order_release);
    }
  }
  std::vector<std::map<std::string, uint64_t>> dma_timings() const {
    if (dma_trace_enabled_.load())
      throw std::runtime_error("Stop native DMA timing before reading records");
    static const std::array<const char*, 14> names{{"channel", "task_id", "layer", "prefetch", "experts",
      "cpp_enqueue_ns", "cpp_dequeue_ns", "first_copy_call_enter_ns", "expert_fields_return_ns",
      "mapping_return_ns", "ready_record_return_ns", "native_tid", "dequeue_cpu_ns", "return_cpu_ns"}};
    std::vector<std::map<std::string, uint64_t>> result;
    size_t n = dma_trace_size_.load(std::memory_order_acquire); result.reserve(n + 1);
    for (size_t i = 0; i < n; ++i) {
      std::map<std::string, uint64_t> row;
      for (size_t j = 0; j < names.size(); ++j) row.emplace(names[j], dma_trace_[i][j]);
      result.push_back(std::move(row));
    }
    result.push_back({{"written", n}, {"dropped", dma_trace_dropped_.load()}});
    return result;
  }
  std::tuple<uint64_t, uint64_t, uint64_t> dma_stats() const {
    return {dma_jobs_.load(std::memory_order_acquire), dma_experts_.load(), dma_fields_.load()};
  }
  unsigned add(uintptr_t flag, uintptr_t cpu, std::pair<uintptr_t, uintptr_t> task,
               uintptr_t ids, uintptr_t weights, uintptr_t mapping, uintptr_t ready, uintptr_t weight_ready,
               Id tokens, Id topk, Id layer, int id_size, int map_size,
               std::shared_ptr<NativeHostPlanner> planner, uintptr_t active_rows = 0) {
    if (!cpu || !task.first || !task.second || !ready || (active_rows && active_rows % alignof(int32_t)) ||
        !flag || flag % alignof(uint32_t) || !ids || !weights || !mapping || !weight_ready || !planner ||
        tokens < 1 || topk < 1 || (id_size != 4 && id_size != 8) || (map_size != 4 && map_size != 8))
      throw std::invalid_argument("Invalid native task registration");
    std::lock_guard<std::mutex> l(registration_);
    unsigned i = count_.load();
    if (i == kMaxChannels || !alive_.load()) throw std::runtime_error("Native task registration is closed/full");
    auto c = std::make_unique<Channel>();
    c->flag = reinterpret_cast<uint32_t*>(flag); c->seen = __atomic_load_n(c->flag, __ATOMIC_ACQUIRE);
    c->cpu = cpu; c->entry = task.first; c->args = task.second; c->ids = ids; c->weights = weights;
    c->active_rows = reinterpret_cast<const int32_t*>(active_rows);
    c->mapping = mapping; c->ready = ready; c->weight_ready = weight_ready; c->tokens = tokens; c->topk = topk; c->layer = layer;
    c->id_size = id_size; c->map_size = map_size; c->planner = std::move(planner);
    channels_[i] = std::move(c); count_.store(i + 1, std::memory_order_release); return i;
  }
  unsigned add_prefetch(uintptr_t flag, uintptr_t ids, uintptr_t weights, uintptr_t mapping,
                        uintptr_t ready, Id tokens, Id topk, Id layer, int id_size, int map_size,
                        Id cap, std::shared_ptr<NativeHostPlanner> planner) {
    return add_prefetch_after(flag, ids, weights, mapping, ready, tokens, topk,
                              layer, id_size, map_size, cap, std::move(planner), -1);
  }
  unsigned add_prefetch_after(uintptr_t flag, uintptr_t ids, uintptr_t weights, uintptr_t mapping,
                        uintptr_t ready, Id tokens, Id topk, Id layer, int id_size, int map_size,
                        Id cap, std::shared_ptr<NativeHostPlanner> planner, Id dependency) {
    return add_prefetch_for_generation(flag, ids, weights, mapping, ready, tokens, topk, layer,
                                       id_size, map_size, cap, std::move(planner), dependency, 0);
  }
  unsigned add_prefetch_for_generation(uintptr_t flag, uintptr_t ids, uintptr_t weights, uintptr_t mapping,
                        uintptr_t ready, Id tokens, Id topk, Id layer, int id_size, int map_size,
                        Id cap, std::shared_ptr<NativeHostPlanner> planner, Id dependency, uintptr_t generation) {
    if (generation && (dependency < 0 || generation % alignof(uint32_t)))
      throw std::invalid_argument("Invalid demand generation pointer");
    if (!flag || flag % alignof(uint32_t) || !ids || !weights || !mapping || !ready || !planner ||
        tokens < 1 || topk < 1 || cap < 1 || (id_size != 4 && id_size != 8) || (map_size != 4 && map_size != 8))
      throw std::invalid_argument("Invalid native prefetch registration");
    std::lock_guard<std::mutex> l(registration_);
    unsigned i = count_.load();
    if (i == kMaxChannels || !alive_.load()) throw std::runtime_error("Native task registration is closed/full");
    auto c = std::make_unique<Channel>();
    c->flag = reinterpret_cast<uint32_t*>(flag); c->seen = __atomic_load_n(c->flag, __ATOMIC_ACQUIRE);
    if (dependency < -1 || dependency >= Id(i) ||
        (dependency >= 0 && channels_[dependency]->prefetch))
      throw std::invalid_argument("Prefetch dependency must name an existing demand channel");
    c->dependency = dependency;
    c->demand_generation = reinterpret_cast<const uint32_t*>(generation);
    c->prefetch = true; c->prefetch_cap = cap; c->ids = ids; c->weights = weights; c->mapping = mapping;
    c->weight_ready = ready; c->tokens = tokens; c->topk = topk; c->layer = layer;
    c->id_size = id_size; c->map_size = map_size; c->planner = std::move(planner);
    channels_[i] = std::move(c); count_.store(i + 1, std::memory_order_release); return i;
  }
  std::pair<uint64_t, uint64_t> demand_stats() const { return {demand_calls_.load(), demand_loads_.load()}; }
  std::pair<uint64_t, uint64_t> prefetch_stats() const { return {prefetched_.load(), prefetch_loads_.load()}; }
  void close() {
    std::lock_guard<std::mutex> close_lock(close_mutex_);
    if (closed_) return;
    alive_.store(false, std::memory_order_release);
    if (poll_.joinable()) poll_.join();
    {
      // Pair shutdown with both wait predicates before waking either consumer.
      std::scoped_lock lock(completion_mutex_, weight_mutex_);
      draining_.store(true, std::memory_order_release);
    }
    completion_cv_.notify_all(); weight_cv_.notify_all();
    if (completion_.joinable()) completion_.join();
    if (dma_.joinable()) dma_.join();
    if (native_dma_.load() && synchronize_stream_(reinterpret_cast<void*>(dma_stream_)))
      throw std::runtime_error("Cannot drain native DMA stream before freeing buffers");
    closed_ = true;
  }
  std::pair<uint64_t, uint64_t> stats() const { return {submitted_.load(), completed_.load()}; }
};
