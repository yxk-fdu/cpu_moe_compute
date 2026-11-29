#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace kt_match_npu {
inline float bf16(float x) {
 uint32_t u; std::memcpy(&u,&x,4); u += 0x7fff + ((u >> 16) & 1); u &= 0xffff0000u;
 std::memcpy(&x,&u,4); return x;
}
// DeepSeek-V4-Flash-0731 routed experts. Callers own BF16 rounding.
inline float deepseek_v4_swiglu(float gate, float up) {
 constexpr float limit = 10.0f;
 gate = std::min(gate, limit);
 up = std::max(-limit, std::min(up, limit));
 return (gate / (1.0f + expf(-gate))) * up;
}
inline void quant_dequant_mxfp8(float* values, int count) {
 for (int base=0; base<count; base+=32) {
  int end=std::min(base+32,count); float maximum=0;
  for(int i=base;i<end;++i) maximum=std::max(maximum,std::fabs(values[i]));
  if(maximum==0) continue;
  int e; std::frexp(maximum,&e); int scale_exp=std::max(-127,std::min(127,e-9));
  float scale=std::ldexp(1.0f,scale_exp);
  for(int i=base;i<end;++i) {
   float x=std::min(448.0f,std::fabs(values[i])/scale);
   int xe; std::frexp(x,&xe); float unit=std::ldexp(1.0f,std::max(-9,xe-4));
   float q=std::nearbyint(x/unit)*unit;
   values[i]=std::copysign(q*scale,values[i]);
  }
 }
}
}  // namespace kt_match_npu
