#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kt_nz::arm {

// Each NZ group stores 32 MXFP4 values (16 bytes) per output row.
inline void prefetch_l2(const uint8_t* address) {
    asm volatile("prfm pldl2keep, [%0]" :: "r"(address));
}

inline void prefetch_l1(const uint8_t* address) {
    asm volatile("prfm pldl1keep, [%0]" :: "r"(address));
}

// Warm the first four down-projection groups while the shared expert activates.
inline void prefetch_down_segment(const uint8_t* weights, int rows, int task, int blocks) {
    const int first = int(int64_t(rows) * task / blocks);
    const int end = int(int64_t(rows) * (task + 1) / blocks);
    for (int group = 0; group < 4; ++group) {
        const auto* base = weights + size_t(group) * rows * 16;
        for (int row = first; row < end; row += 4)
            prefetch_l2(base + size_t(row) * 16);
    }
}

// Distances and cache levels are tuned for cold NZ weights.
inline void prefetch_next_groups(const uint8_t* weights, size_t stride, int remaining, int rows) {
    for (int group = 4; group < std::min(8, remaining); ++group) {
        const auto* base = weights + size_t(group) * stride;
        #pragma GCC unroll 4
        for (int offset = 0; offset < 256; offset += 64) {
            if (offset < rows * 16)
                prefetch_l2(base + offset);
        }
    }
}

inline void prefetch_first_groups(const uint8_t* weights, size_t stride, int rows) {
    const int bytes = std::min(512, rows * 16);
    for (int group = 0; group < 4; ++group)
        for (int offset = 0; offset < bytes; offset += 64)
            prefetch_l2(weights + size_t(group) * stride + offset);
}

inline void prefetch_row_pair(const uint8_t* weights, const uint8_t* scales, size_t stride,
                              int groups, int group, int row, int rows) {
    if ((row & 3) == 0) {
        if (group + 8 <= groups) {
            #pragma GCC unroll 4
            for (int next = 4; next < 8; ++next)
                prefetch_l2(weights + size_t(next) * stride + row * 16);
        }
        if (row + 16 < rows) {
            #pragma GCC unroll 4
            for (int current = 0; current < 4; ++current)
                prefetch_l1(weights + size_t(current) * stride + (row + 16) * 16);
        }
    }
    if ((group & 63) == 0 && row + 9 < rows) {
        const auto* next = scales + size_t(row + 8) * groups;
        prefetch_l2(next);
        prefetch_l2(next + groups);
    }
}

}  // namespace kt_nz::arm
