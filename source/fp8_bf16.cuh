// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Two E4M3 bytes -> BF16x2 (low byte -> low half). Exact: every E4M3 value is an F16 and a BF16.
// SM120 has a one-instruction cvt; SM100-family goes through F16.
__device__ __forceinline__ uint32_t kern_e4m3x2_to_bf16x2(uint16_t raw) {
  uint32_t out;
#if __CUDA_ARCH__ >= 1200
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
#else
  uint32_t h;
  float lo, hi;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(raw));
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, u; }"
      : "=f"(lo), "=f"(hi) : "r"(h));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
#endif
  return out;
}
