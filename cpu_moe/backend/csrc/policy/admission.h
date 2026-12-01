// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "policy/lrc.h"
#include <stdexcept>

struct NativePlan {
  std::vector<Id> mapping;
  std::vector<std::pair<Id, Id>> loads;
  std::vector<std::vector<Id>> ids;
  std::vector<std::vector<double>> weights;
};

// Same admission arithmetic, ordering and LRC state as HostTransferPolicy.
// One instance is shared by eager calls and every captured shape of a layer.
class NativeHostPlanner {
  Id experts_, slots_, layer_, numerator_, denominator_, max_transfers_, npu_fixed_cost_, cpu_extra_cost_;
  Policy* lrc_;
  std::vector<double> scores_;
  std::mutex mutex_;
 public:
  NativeHostPlanner(Id experts, Id slots, Id layer, Id numerator, Id denominator,
                    Id max_transfers, Policy* lrc,
                    std::vector<double> scores, Id npu_fixed_cost = 0, Id cpu_extra_cost = -1)
      : experts_(experts), slots_(slots), layer_(layer), numerator_(numerator),
        denominator_(denominator), max_transfers_(max_transfers), npu_fixed_cost_(npu_fixed_cost),
        cpu_extra_cost_(cpu_extra_cost == -1 ? numerator : cpu_extra_cost),
        lrc_(lrc), scores_(std::move(scores)) {
    if (experts < 1 || slots < 0 || slots > experts || denominator < 1 || numerator < 0 ||
        numerator > denominator || max_transfers < 0 || npu_fixed_cost < 0 || cpu_extra_cost_ < 0 ||
        scores_.size() != size_t(experts))
      throw std::invalid_argument("Invalid native planner configuration");
  }

  Id experts() const { return experts_; }
  Id slots() const { return slots_; }

  NativePlan plan(std::vector<std::vector<Id>> ids,
                  std::vector<std::vector<double>> weights, std::vector<Id> mapping) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (mapping.size() != size_t(experts_) || ids.size() != weights.size())
      throw std::invalid_argument("Host route/mapping shape mismatch");
    std::vector<Id> owners(slots_, -1), counts(experts_, 0), order;
    std::unordered_set<Id> protected_ids;
    for (Id e = 0; e < experts_; ++e) {
      Id s = mapping[e];
      if (s < -1 || s >= slots_ || (s >= 0 && owners[s] >= 0))
        throw std::invalid_argument("Invalid or duplicate resident slot");
      if (s >= 0) owners[s] = e;
    }
    for (size_t r = 0; r < ids.size(); ++r) {
      if (ids[r].size() != weights[r].size()) throw std::invalid_argument("Route width mismatch");
      for (size_t c = 0; c < ids[r].size(); ++c) {
        Id e = ids[r][c];
        if (e < 0 || e >= experts_ || weights[r][c] == 0) {
          ids[r][c] = -1; weights[r][c] = 0; continue;
        }
        if (counts[e]++ == 0) order.push_back(e);
        protected_ids.insert(e);
      }
    }
    for (Id e = 0; e < experts_; ++e) scores_[e] = scores_[e] * 0.99 + counts[e];
    std::vector<Id> residents, cold, targets, missing;
    for (Id s = 0; s < slots_; ++s) if (owners[s] < 0) targets.push_back(s);
    // Python owners are inserted in expert-ID order, not slot order.
    for (Id e = 0; e < experts_; ++e) if (mapping[e] >= 0) {
      residents.push_back(e);
      if (!protected_ids.count(e)) cold.push_back(e);
    }
    if (lrc_) {
      std::lock_guard<std::recursive_mutex> state_lock(lrc_->state_mutex);
      lrc_->observe_values(layer_, ids, weights, true);
      cold = lrc_->choose(layer_, residents, protected_ids, cold.size());
    } else {
      std::stable_sort(cold.begin(), cold.end(), [&](Id a, Id b) {
        return scores_[a] == scores_[b] ? a < b : scores_[a] < scores_[b];
      });
    }
    for (Id e : cold) targets.push_back(mapping[e]);
    for (Id e : order) if (mapping[e] < 0) missing.push_back(e);
    std::stable_sort(missing.begin(), missing.end(), [&](Id a, Id b) {
      if (counts[a] != counts[b]) return counts[a] > counts[b];
      return scores_[a] == scores_[b] ? a < b : scores_[a] > scores_[b];
    });
    const auto cpu_cost = [&](Id e) -> __int128 {
      return numerator_ + static_cast<__int128>(counts[e] - 1) * cpu_extra_cost_;
    };
    Id n = 0;
    __int128 remaining_cpu = 0;
    for (Id e : missing) remaining_cpu += cpu_cost(e);
    const Id copy_unit = denominator_ - numerator_;
    __int128 best_cost = std::max(remaining_cpu, static_cast<__int128>(npu_fixed_cost_));
    const Id limit = std::min<Id>({Id(missing.size()), Id(targets.size()), max_transfers_});
    for (Id copied = 1; copied <= limit; ++copied) {
      remaining_cpu -= cpu_cost(missing[copied - 1]);
      __int128 copy_cost = static_cast<__int128>(copied) * copy_unit + npu_fixed_cost_;
      __int128 cost = std::max(remaining_cpu, copy_cost);
      if (cost < best_cost) { best_cost = cost; n = copied; }
    }
    NativePlan out{mapping, {}, std::move(ids), std::move(weights)};
    for (Id i = 0; i < n; ++i) {
      Id e = missing[i], slot = targets[i], victim = owners[slot];
      if (victim >= 0) out.mapping[victim] = -1;
      out.mapping[e] = slot; out.loads.emplace_back(slot, e);
    }
    for (size_t r = 0; r < out.ids.size(); ++r)
      for (size_t c = 0; c < out.ids[r].size(); ++c) {
        Id e = out.ids[r][c];
        if (e < 0 || out.mapping[e] >= 0) {
          out.ids[r][c] = -1;
          out.weights[r][c] = 0;
        }
      }
    return out;
  }

  // Predictions read the target layer's history; they are NOT observations.
  NativePlan plan_prefetch(const std::vector<std::vector<Id>>& ids,
                           const std::vector<std::vector<double>>& weights,
                           std::vector<Id> mapping, Id cap) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cap < 1 || mapping.size() != size_t(experts_) || ids.size() != weights.size())
      throw std::invalid_argument("Invalid native prefetch shape/cap");
    std::vector<Id> owners(slots_, -1), residents, targets, candidates, counts(experts_, 0);
    std::vector<double> best(experts_, -std::numeric_limits<double>::infinity());
    std::unordered_set<Id> predicted;
    for (Id e = 0; e < experts_; ++e) {
      Id slot = mapping[e];
      if (slot < -1 || slot >= slots_ || (slot >= 0 && owners[slot] >= 0))
        throw std::invalid_argument("Invalid or duplicate resident slot");
      if (slot >= 0) { owners[slot] = e; residents.push_back(e); }
    }
    for (size_t r = 0; r < ids.size(); ++r) {
      if (ids[r].size() != weights[r].size()) throw std::invalid_argument("Route width mismatch");
      for (size_t c = 0; c < ids[r].size(); ++c) {
        Id e = ids[r][c];
        if (e < 0 || e >= experts_) continue;
        predicted.insert(e);
        if (counts[e]++ == 0 && mapping[e] < 0) candidates.push_back(e);
        best[e] = std::max(best[e], weights[r][c]);
      }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](Id a, Id b) {
      if (counts[a] != counts[b]) return counts[a] > counts[b];
      return best[a] > best[b];
    });
    for (Id slot = 0; slot < slots_; ++slot) if (owners[slot] < 0) targets.push_back(slot);
    std::vector<Id> cold;
    if (lrc_) cold = lrc_->choose(layer_, residents, predicted, cap);
    else for (Id e : residents) if (!predicted.count(e)) cold.push_back(e);
    for (Id e : cold) targets.push_back(mapping[e]);
    NativePlan out{std::move(mapping), {}, ids, weights};
    for (Id i = 0; i < std::min<Id>({cap, Id(candidates.size()), Id(targets.size())}); ++i) {
      Id slot = targets[i], victim = owners[slot], e = candidates[i];
      if (victim >= 0) out.mapping[victim] = -1;
      out.mapping[e] = slot; out.loads.emplace_back(slot, e);
    }
    return out;
  }

  std::vector<std::pair<Id, Id>> prepare(uintptr_t ids, uintptr_t weights, uintptr_t mapping,
                                       Id tokens, Id topk, int id_size, int map_size) {
    return prepare_impl(ids, weights, mapping, tokens, topk, id_size, map_size, -1);
  }
  std::vector<std::pair<Id, Id>> prepare_prefetch(uintptr_t ids, uintptr_t weights, uintptr_t mapping,
                                       Id tokens, Id topk, int id_size, int map_size, Id cap) {
    if (cap < 1) throw std::invalid_argument("Prefetch cap must be positive");
    return prepare_impl(ids, weights, mapping, tokens, topk, id_size, map_size, cap);
  }

 private:
  std::vector<std::pair<Id, Id>> prepare_impl(uintptr_t ids, uintptr_t weights, uintptr_t mapping,
                                       Id tokens, Id topk, int id_size, int map_size, Id prefetch_cap) {
    if (!ids || !weights || !mapping || tokens < 1 || topk < 1 ||
        (id_size != 4 && id_size != 8) || (map_size != 4 && map_size != 8))
      throw std::invalid_argument("Invalid native pinned route buffers");
    auto read = [](uintptr_t p, Id i, int size) -> Id {
      return size == 4 ? read_scalar<int32_t>(reinterpret_cast<void*>(p + i * size))
                       : read_scalar<int64_t>(reinterpret_cast<void*>(p + i * size));
    };
    auto write = [](uintptr_t p, Id i, int size, Id value) {
      if (size == 4) { auto v = int32_t(value); std::memcpy(reinterpret_cast<void*>(p + i * size), &v, size); }
      else std::memcpy(reinterpret_cast<void*>(p + i * size), &value, size);
    };
    std::vector<std::vector<Id>> rows(tokens, std::vector<Id>(topk));
    std::vector<std::vector<double>> scores(tokens, std::vector<double>(topk));
    std::vector<Id> map(experts_);
    for (Id e = 0; e < experts_; ++e) map[e] = read(mapping, e, map_size);
    for (Id r = 0; r < tokens; ++r) for (Id c = 0; c < topk; ++c) {
      rows[r][c] = read(ids, r * topk + c, id_size);
      scores[r][c] = read_scalar<float>(reinterpret_cast<void*>(weights + (r * topk + c) * sizeof(float)));
    }
    auto out = prefetch_cap >= 0 ? plan_prefetch(rows, scores, std::move(map), prefetch_cap)
                                : plan(std::move(rows), std::move(scores), std::move(map));
    for (Id e = 0; e < experts_; ++e) write(mapping, e, map_size, out.mapping[e]);
    if (prefetch_cap < 0) for (Id r = 0; r < tokens; ++r) for (Id c = 0; c < topk; ++c) {
      write(ids, r * topk + c, id_size, out.ids[r][c]);
      float w = out.weights[r][c];
      std::memcpy(reinterpret_cast<void*>(weights + (r * topk + c) * sizeof(float)), &w, sizeof(float));
    }
    return out.loads;
  }
};
