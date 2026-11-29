#pragma once

#include <array>
#include <cstdint>

namespace kt_nz {

inline constexpr int kTokenTile = 6;
inline constexpr int kRowsPerJob = 160;
using InputTile = std::array<const uint16_t*, kTokenTile>;
using OutputTile = std::array<float*, kTokenTile>;

namespace simd {
void prepare(float* input, uint16_t* packed, int size);
void project(const uint8_t* weights, const uint8_t* scales, int rows, int groups,
             int first, int count, const InputTile& input, const OutputTile& output, int tokens);
}  // namespace simd

#if defined(KT_NZ_SVE256)
namespace sve256 {
void prepare(float* input, uint16_t* packed, int size);
void activate(const float* gate, const float* up, uint16_t* packed, int size);
void combine(const float* const* values, const float* scores, int routes,
             uint16_t* output, int size);

void project(const uint8_t* weights, const uint8_t* scales, int rows, int groups,
             int first, int count, const InputTile& input, const OutputTile& output, int tokens);
}  // namespace sve256
#endif

}  // namespace kt_nz
