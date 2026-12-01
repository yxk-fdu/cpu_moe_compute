#pragma once

#include <arm_neon.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <sys/prctl.h>

#include "numerics.hpp"
#include "kernels.hpp"

namespace kt_nz::arm {
inline bool supported() {
  return (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0;
}

#if defined(KT_NZ_SVE256)
inline bool sve256_supported() {
#if defined(HWCAP_SVE) && defined(HWCAP2_SVE2) && defined(HWCAP2_SVEBF16) && defined(PR_SVE_GET_VL)
  static const bool capable = (getauxval(AT_HWCAP) & HWCAP_SVE) &&
      (getauxval(AT_HWCAP2) & (HWCAP2_SVE2 | HWCAP2_SVEBF16)) == (HWCAP2_SVE2 | HWCAP2_SVEBF16);
  static thread_local const bool width_ok = capable && [] {
    const int vl = prctl(PR_SVE_GET_VL);
    return vl >= 0 && (vl & PR_SVE_VL_LEN_MASK) == 32;
  }();
  return width_ok;
#else
  return false;
#endif
}
#endif
} // namespace kt_nz::arm


namespace kt_nz::arm {
struct alignas(64) WeightTable {
  uint16_t scale[256][16];

  WeightTable() {
    constexpr int fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int exponent = 0; exponent < 256; ++exponent) {
      for (int nibble = 0; nibble < 16; ++nibble) {
        const float value = std::ldexp(float(fp4[nibble]), exponent - 128);
        uint32_t bits = std::bit_cast<uint32_t>(value);
        // AVX512 BF16 conversion flushes FP32 subnormals to signed zero.
        if ((bits & 0x7fffffff) < 0x00800000) bits &= 0x80000000;
        else bits += 0x7fff + ((bits >> 16) & 1u);
        scale[exponent][nibble] = uint16_t(bits >> 16);
      }
    }
  }
};

using Accumulators = std::array<float32x4_t, 4>;
inline float reduce(const Accumulators& sum) {
  // Match the x86 reduction tree even with -ffast-math.
  auto low = vaddq_f32(sum[2], sum[0]);
  auto high = vaddq_f32(sum[3], sum[1]);
  asm volatile("" : "+w"(low), "+w"(high));
  auto four = vaddq_f32(high, low);
  asm volatile("" : "+w"(four));
  auto two = vadd_f32(vget_high_f32(four), vget_low_f32(four));
  asm volatile("" : "+w"(two));
  return vget_lane_f32(vpadd_f32(two, two), 0);
}


}  // namespace kt_nz::arm
