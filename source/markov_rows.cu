// SPDX-License-Identifier: Apache-2.0
// Adapted from kern/tools/kernels-src/markov_rows.cu for SM120.
// Includes SM120 Tensor-Core fused Markov fold_proj + fold_bias + base_logits + softcap + vocab mask + argmax
// with L2 eviction policy pinning (evict_last on first ~87 MiB of fold_weight, evict_first on tail & logits).
#include <cuda_bf16.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

struct Pair {
  float v;
  int i;
};

__device__ static inline Pair pick(Pair a, Pair b) {
  return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

template <int BLOCK>
__device__ static inline Pair block_reduce(Pair best) {
  __shared__ float sv[BLOCK];
  __shared__ int si[BLOCK];
  sv[threadIdx.x] = best.v;
  si[threadIdx.x] = best.i;
  __syncthreads();
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      Pair o = {sv[threadIdx.x + stride], si[threadIdx.x + stride]};
      Pair m = pick({sv[threadIdx.x], si[threadIdx.x]}, o);
      sv[threadIdx.x] = m.v;
      si[threadIdx.x] = m.i;
    }
    __syncthreads();
  }
  return {sv[0], si[0]};
}

__device__ static __forceinline__ float tanh_approx_f32(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ static __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ static __forceinline__ uint64_t make_policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ static __forceinline__ uint64_t make_policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ static __forceinline__ uint4 ld_u4_policy(const uint4* ptr, uint64_t policy) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(policy));
  return v;
}

__device__ static __forceinline__ float ld_bf16_evict_first(const __nv_bfloat16* ptr, uint64_t policy) {
  unsigned short raw;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
               : "=h"(raw)
               : "l"(ptr), "l"(policy));
  __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&raw);
  return __bfloat162float(b);
}

// ============================================================================
// Tensor-Core Fused Markov fold_proj + add_softcap_mask + argmax_partial (K = 256)
// Grid: [220, 1, 1] (2 CTAs/SM on 110 SMs), Block: [256, 1, 1] (8 warps)
// Each warp processes 16 vocab rows x up to 8 seqs in 16 mma.m16n8k16 instructions
// (zero warp shuffles in hot loop, latent [8, 256] held entirely in 32 B-fragment regs!).
// Pins first 196 CTAs (~87.0 MiB) of fold_weight in SM120 96 MiB L2 via evict_last;
// streams remaining ~10.7 MiB + fold_bias + base_logits via evict_first.
// ============================================================================

constexpr int kMarkovPinCtas = 196;  // 196/220 * 97.68 MiB = 87.0 MiB (< 96 MiB L2)
constexpr int kMarkovWarps = 8;
constexpr int kSmemStride = 72;      // 64 + 8 bf16 padding to eliminate bank conflicts

__device__ static __forceinline__ void markov_tc_chunk8(
    const __nv_bfloat16* __restrict__ latent,       // [n_s, 256]
    const __nv_bfloat16* __restrict__ fold_weight,  // [vocab_padded, 256]
    const __nv_bfloat16* __restrict__ fold_bias,    // [vocab_padded]
    const __nv_bfloat16* __restrict__ base_logits,  // [n_s, num_steps, vocab_padded]
    float* __restrict__ pmax,                       // [n_s, gridDim.x]
    int* __restrict__ pidx,                         // [n_s, gridDim.x]
    int n_s,                                        // 1..8
    int step,
    float softcap,
    int vocab_padded,
    int vocab_unpadded,
    int num_steps,
    __nv_bfloat16 s_w[kMarkovWarps][16][kSmemStride],
    float s_pv[kMarkovWarps][8],
    int s_pi[kMarkovWarps][8]) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;   // 0..7
  const int tid4 = lane & 3;   // 0..3
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;

  const uint64_t pol_first = make_policy_evict_first();
  const uint64_t w_policy = (cta < kMarkovPinCtas) ? make_policy_evict_last() : pol_first;

  // Load entire latent[0..n_s-1, 0..255] directly into 32 B-fragment registers (0 spills!).
  uint32_t lb0[16], lb1[16];
  if (gid < n_s) {
    const __nv_bfloat16* lrow = latent + static_cast<long long>(gid) * 256;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      int kc = ks * 16;
      lb0[ks] = *reinterpret_cast<const uint32_t*>(lrow + kc + 2 * tid4);
      lb1[ks] = *reinterpret_cast<const uint32_t*>(lrow + kc + 8 + 2 * tid4);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      lb0[ks] = 0u;
      lb1[ks] = 0u;
    }
  }

  const int total_tiles = (vocab_unpadded + 15) >> 4;  // 16 vocab rows per tile
  const int t_lo = (cta * total_tiles) / n_ctas;
  const int t_hi = ((cta + 1) * total_tiles) / n_ctas;
  const float inv_softcap = 1.0f / softcap;

  const int s0 = 2 * tid4;      // 0, 2, 4, 6
  const int s1 = 2 * tid4 + 1;  // 1, 3, 5, 7
  const bool has_s0 = (s0 < n_s);
  const bool has_s1 = (s1 < n_s);
  const __nv_bfloat16* base_s0 =
      has_s0 ? (base_logits + (static_cast<long long>(s0) * num_steps + step) * vocab_padded) : nullptr;
  const __nv_bfloat16* base_s1 =
      has_s1 ? (base_logits + (static_cast<long long>(s1) * num_steps + step) * vocab_padded) : nullptr;

  Pair best0 = {-__builtin_inff(), INT_MAX};
  Pair best1 = {-__builtin_inff(), INT_MAX};

  // Lane load coordinates for 16 x 64 bf16 tile (8 lanes x 8 bf16 = 64 bf16 = 128B per row).
  const int lr = lane >> 3;        // 0..3
  const int lc = (lane & 7) * 8;   // 0, 8, ..., 56

  auto eval_and_pick = [&](Pair& best, float dot, float fb, float base, int v) {
    float sb = __bfloat162float(__float2bfloat16_rn(dot));
    float bias_bf = __bfloat162float(__float2bfloat16_rn(sb + fb));
    float x = __bfloat162float(__float2bfloat16_rn(base + bias_bf));
    float y = __bfloat162float(__float2bfloat16_rn(softcap * tanh_approx_f32(x * inv_softcap)));
    if (isnan(y)) y = -__builtin_inff();
    best = pick(best, {y, v});
  };

  for (int tile = t_lo + warp_id; tile < t_hi; tile += kMarkovWarps) {
    const int v0 = tile * 16;
    const bool full_tile = (v0 + 16 <= vocab_unpadded);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 4 K-chunks of 64 (total K = 256).
#pragma unroll
    for (int kc64 = 0; kc64 < 4; ++kc64) {
      const int k_base = kc64 * 64;
      // 4 coalesced 128-bit LDG.E.NA.128 loads per lane (total 16 x 64 bf16 = 2 KB).
      if (full_tile) {
#pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
          int r = rg * 4 + lr;
          const uint4* wptr = reinterpret_cast<const uint4*>(
              fold_weight + static_cast<long long>(v0 + r) * 256 + k_base + lc);
          *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = ld_u4_policy(wptr, w_policy);
        }
      } else {
#pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
          int r = rg * 4 + lr;
          if (v0 + r < vocab_unpadded) {
            const uint4* wptr = reinterpret_cast<const uint4*>(
                fold_weight + static_cast<long long>(v0 + r) * 256 + k_base + lc);
            *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = ld_u4_policy(wptr, w_policy);
          } else {
            *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncwarp();

      // 4 Tensor Core m16n8k16 ops (zero bank conflicts via kSmemStride = 72).
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int lk = ks * 16;
        int gk = kc64 * 4 + ks;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][lk + 2 * tid4]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][lk + 2 * tid4]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid][lk + 8 + 2 * tid4]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[warp_id][gid + 8][lk + 8 + 2 * tid4]);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, lb0[gk], lb1[gk]);
      }
      __syncwarp();
    }

    // Fused epilogue directly from registers (no s_dot smem!).
    const int va = v0 + gid;
    const int vb = v0 + gid + 8;
    if (va < vocab_unpadded) {
      float fba = ld_bf16_evict_first(fold_bias + va, pol_first);
      if (has_s0) eval_and_pick(best0, d0, fba, ld_bf16_evict_first(base_s0 + va, pol_first), va);
      if (has_s1) eval_and_pick(best1, d1, fba, ld_bf16_evict_first(base_s1 + va, pol_first), va);
    }
    if (vb < vocab_unpadded) {
      float fbb = ld_bf16_evict_first(fold_bias + vb, pol_first);
      if (has_s0) eval_and_pick(best0, d2, fbb, ld_bf16_evict_first(base_s0 + vb, pol_first), vb);
      if (has_s1) eval_and_pick(best1, d3, fbb, ld_bf16_evict_first(base_s1 + vb, pol_first), vb);
    }
  }

  // Reduce best0 (seq 2*tid4) and best1 (seq 2*tid4+1) across the 8 gid lanes sharing tid4 (offsets 16, 8, 4).
#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    float ov0 = __shfl_down_sync(0xffffffffu, best0.v, off);
    int oi0 = __shfl_down_sync(0xffffffffu, best0.i, off);
    best0 = pick(best0, {ov0, oi0});
    float ov1 = __shfl_down_sync(0xffffffffu, best1.v, off);
    int oi1 = __shfl_down_sync(0xffffffffu, best1.i, off);
    best1 = pick(best1, {ov1, oi1});
  }
  if (gid == 0) {
    if (has_s0) {
      s_pv[warp_id][s0] = best0.v;
      s_pi[warp_id][s0] = best0.i;
    }
    if (has_s1) {
      s_pv[warp_id][s1] = best1.v;
      s_pi[warp_id][s1] = best1.i;
    }
  }
  __syncthreads();

  // Warp 0 reduces across the 8 warps for each seq 0..n_s-1.
  if (warp_id == 0) {
    for (int s = 0; s < n_s; ++s) {
      Pair p = (lane < kMarkovWarps) ? Pair{s_pv[lane][s], s_pi[lane][s]}
                                     : Pair{-__builtin_inff(), INT_MAX};
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, p.v, off);
        int oi = __shfl_down_sync(0xffffffffu, p.i, off);
        p = pick(p, {ov, oi});
      }
      if (lane == 0) {
        pmax[static_cast<long long>(s) * n_ctas + cta] = p.v;
        pidx[static_cast<long long>(s) * n_ctas + cta] = p.i;
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_softcap_argmax_partial(
    const __nv_bfloat16* __restrict__ latent,
    const __nv_bfloat16* __restrict__ fold_weight,
    const __nv_bfloat16* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ base_logits,
    float* __restrict__ pmax,
    int* __restrict__ pidx,
    int seqs,
    int step,
    float softcap,
    int vocab_padded,
    int vocab_unpadded,
    int num_steps) {
  __shared__ __align__(16) __nv_bfloat16 s_w[kMarkovWarps][16][kSmemStride];  // 18,432 B
  __shared__ float s_pv[kMarkovWarps][8];
  __shared__ int s_pi[kMarkovWarps][8];

  for (int s0 = 0; s0 < seqs; s0 += 8) {
    int n_s = min(8, seqs - s0);
    markov_tc_chunk8(
        latent + static_cast<long long>(s0) * 256,
        fold_weight,
        fold_bias,
        base_logits + static_cast<long long>(s0) * num_steps * vocab_padded,
        pmax + static_cast<long long>(s0) * gridDim.x,
        pidx + static_cast<long long>(s0) * gridDim.x,
        n_s, step, softcap, vocab_padded, vocab_unpadded, num_steps, s_w, s_pv, s_pi);
    if (s0 + 8 < seqs) __syncthreads();
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
}

// ============================================================================
// FP8 E4M3 per-row Tensor-Core Fused Markov fold_proj + add_softcap_mask + argmax_partial
// fold_weight_fp8 [vocab_padded, 256] is 49.08 MiB -> 100% resident in SM120 96 MiB L2!
// Converts FP8 -> BF16 via 1-cycle `cvt.rn.bf16x2.e4m3x2` and scales by fold_scale[v].
// ============================================================================
constexpr int kSmemStrideFp8 = 80;  // 64 + 16 B padding: 16B aligned & zero bank conflicts

__device__ static __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2_mk(uint16_t raw) {
  uint32_t res;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(raw));
  return res;
}

__device__ static __forceinline__ float ld_f32_evict_last(const float* ptr, uint64_t policy) {
  float v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;"
               : "=f"(v)
               : "l"(ptr), "l"(policy));
  return v;
}

__device__ static __forceinline__ void markov_tc_chunk8_fp8(
    const __nv_bfloat16* __restrict__ latent,         // [n_s, 256]
    const uint8_t* __restrict__ fold_weight_fp8,      // [vocab_padded, 256]
    const float* __restrict__ fold_scale,             // [vocab_padded]
    const __nv_bfloat16* __restrict__ fold_bias,      // [vocab_padded]
    const __nv_bfloat16* __restrict__ base_logits,    // [n_s, num_steps, vocab_padded]
    float* __restrict__ pmax,                         // [n_s, gridDim.x]
    int* __restrict__ pidx,                           // [n_s, gridDim.x]
    int n_s,
    int step,
    float softcap,
    int vocab_padded,
    int vocab_unpadded,
    int num_steps,
    uint8_t s_w[kMarkovWarps][16][kSmemStrideFp8],
    float s_pv[kMarkovWarps][8],
    int s_pi[kMarkovWarps][8]) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;   // 0..7
  const int tid4 = lane & 3;   // 0..3
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;

  const uint64_t pol_first = make_policy_evict_first();
  const uint64_t pol_last = make_policy_evict_last();

  uint32_t lb0[16], lb1[16];
  if (gid < n_s) {
    const __nv_bfloat16* lrow = latent + static_cast<long long>(gid) * 256;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      int kc = ks * 16;
      lb0[ks] = *reinterpret_cast<const uint32_t*>(lrow + kc + 2 * tid4);
      lb1[ks] = *reinterpret_cast<const uint32_t*>(lrow + kc + 8 + 2 * tid4);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      lb0[ks] = 0u;
      lb1[ks] = 0u;
    }
  }

  const int total_tiles = (vocab_unpadded + 15) >> 4;
  const int t_lo = (cta * total_tiles) / n_ctas;
  const int t_hi = ((cta + 1) * total_tiles) / n_ctas;
  const float inv_softcap = 1.0f / softcap;

  const int s0 = 2 * tid4;
  const int s1 = 2 * tid4 + 1;
  const bool has_s0 = (s0 < n_s);
  const bool has_s1 = (s1 < n_s);
  const __nv_bfloat16* base_s0 =
      has_s0 ? (base_logits + (static_cast<long long>(s0) * num_steps + step) * vocab_padded) : nullptr;
  const __nv_bfloat16* base_s1 =
      has_s1 ? (base_logits + (static_cast<long long>(s1) * num_steps + step) * vocab_padded) : nullptr;

  Pair best0 = {-__builtin_inff(), INT_MAX};
  Pair best1 = {-__builtin_inff(), INT_MAX};

  // Lane load coordinates for 16 x 64 FP8 tile (4 lanes x 16B = 64B per row -> 2 loads/lane).
  const int lr = lane >> 2;        // 0..7
  const int lc = (lane & 3) * 16;  // 0, 16, 32, 48

  auto eval_and_pick = [&](Pair& best, float dot, float fb, float base, int v) {
    float sb = __bfloat162float(__float2bfloat16_rn(dot));
    float bias_bf = __bfloat162float(__float2bfloat16_rn(sb + fb));
    float x = __bfloat162float(__float2bfloat16_rn(base + bias_bf));
    float y = __bfloat162float(__float2bfloat16_rn(softcap * tanh_approx_f32(x * inv_softcap)));
    if (isnan(y)) y = -__builtin_inff();
    best = pick(best, {y, v});
  };

  for (int tile = t_lo + warp_id; tile < t_hi; tile += kMarkovWarps) {
    const int v0 = tile * 16;
    const bool full_tile = (v0 + 16 <= vocab_unpadded);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll
    for (int kc64 = 0; kc64 < 4; ++kc64) {
      const int k_base = kc64 * 64;
      if (full_tile) {
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
          int r = rg * 8 + lr;
          const uint4* wptr = reinterpret_cast<const uint4*>(
              fold_weight_fp8 + static_cast<long long>(v0 + r) * 256 + k_base + lc);
          *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = ld_u4_policy(wptr, pol_last);
        }
      } else {
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
          int r = rg * 8 + lr;
          if (v0 + r < vocab_unpadded) {
            const uint4* wptr = reinterpret_cast<const uint4*>(
                fold_weight_fp8 + static_cast<long long>(v0 + r) * 256 + k_base + lc);
            *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = ld_u4_policy(wptr, pol_last);
          } else {
            *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncwarp();

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int lk = ks * 16;
        int gk = kc64 * 4 + ks;
        uint32_t a0 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid][lk + 2 * tid4]));
        uint32_t a1 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid + 8][lk + 2 * tid4]));
        uint32_t a2 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid][lk + 8 + 2 * tid4]));
        uint32_t a3 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid + 8][lk + 8 + 2 * tid4]));
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, lb0[gk], lb1[gk]);
      }
      __syncwarp();
    }

    const int va = v0 + gid;
    const int vb = v0 + gid + 8;
    if (va < vocab_unpadded) {
      float sa = ld_f32_evict_last(fold_scale + va, pol_last);
      float fba = ld_bf16_evict_first(fold_bias + va, pol_first);
      if (has_s0) eval_and_pick(best0, d0 * sa, fba, ld_bf16_evict_first(base_s0 + va, pol_first), va);
      if (has_s1) eval_and_pick(best1, d1 * sa, fba, ld_bf16_evict_first(base_s1 + va, pol_first), va);
    }
    if (vb < vocab_unpadded) {
      float sb = ld_f32_evict_last(fold_scale + vb, pol_last);
      float fbb = ld_bf16_evict_first(fold_bias + vb, pol_first);
      if (has_s0) eval_and_pick(best0, d2 * sb, fbb, ld_bf16_evict_first(base_s0 + vb, pol_first), vb);
      if (has_s1) eval_and_pick(best1, d3 * sb, fbb, ld_bf16_evict_first(base_s1 + vb, pol_first), vb);
    }
  }

#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    float ov0 = __shfl_down_sync(0xffffffffu, best0.v, off);
    int oi0 = __shfl_down_sync(0xffffffffu, best0.i, off);
    best0 = pick(best0, {ov0, oi0});
    float ov1 = __shfl_down_sync(0xffffffffu, best1.v, off);
    int oi1 = __shfl_down_sync(0xffffffffu, best1.i, off);
    best1 = pick(best1, {ov1, oi1});
  }
  if (gid == 0) {
    if (has_s0) {
      s_pv[warp_id][s0] = best0.v;
      s_pi[warp_id][s0] = best0.i;
    }
    if (has_s1) {
      s_pv[warp_id][s1] = best1.v;
      s_pi[warp_id][s1] = best1.i;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    for (int s = 0; s < n_s; ++s) {
      Pair p = (lane < kMarkovWarps) ? Pair{s_pv[lane][s], s_pi[lane][s]}
                                     : Pair{-__builtin_inff(), INT_MAX};
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, p.v, off);
        int oi = __shfl_down_sync(0xffffffffu, p.i, off);
        p = pick(p, {ov, oi});
      }
      if (lane == 0) {
        pmax[static_cast<long long>(s) * n_ctas + cta] = p.v;
        pidx[static_cast<long long>(s) * n_ctas + cta] = p.i;
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_fp8_softcap_argmax_partial(
    const __nv_bfloat16* __restrict__ latent,
    const uint8_t* __restrict__ fold_weight_fp8,
    const float* __restrict__ fold_scale,
    const __nv_bfloat16* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ base_logits,
    float* __restrict__ pmax,
    int* __restrict__ pidx,
    int seqs,
    int step,
    float softcap,
    int vocab_padded,
    int vocab_unpadded,
    int num_steps) {
  __shared__ __align__(16) uint8_t s_w[kMarkovWarps][16][kSmemStrideFp8];  // 10,240 B
  __shared__ float s_pv[kMarkovWarps][8];
  __shared__ int s_pi[kMarkovWarps][8];

  for (int s0 = 0; s0 < seqs; s0 += 8) {
    int n_s = min(8, seqs - s0);
    markov_tc_chunk8_fp8(
        latent + static_cast<long long>(s0) * 256,
        fold_weight_fp8,
        fold_scale,
        fold_bias,
        base_logits + static_cast<long long>(s0) * num_steps * vocab_padded,
        pmax + static_cast<long long>(s0) * gridDim.x,
        pidx + static_cast<long long>(s0) * gridDim.x,
        n_s, step, softcap, vocab_padded, vocab_unpadded, num_steps, s_w, s_pv, s_pi);
    if (s0 + 8 < seqs) __syncthreads();
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
}

// PDL-chained final argmax over up to 256 partial CTAs (grid [seqs, 1, 1], block [256, 1, 1]).
extern "C" __global__ void kern_markov_argmax_final_pdl(
    const float* __restrict__ pmax,
    const int* __restrict__ pidx,
    long long* __restrict__ out,
    int out_stride,
    int nb) {
  asm volatile("griddepcontrol.wait;\n" ::);
  Pair best = {-__builtin_inff(), INT_MAX};
  if (threadIdx.x < nb) {
    best = {pmax[blockIdx.x * nb + threadIdx.x],
            pidx[blockIdx.x * nb + threadIdx.x]};
  }
  best = block_reduce<256>(best);
  if (threadIdx.x == 0) out[(long long)blockIdx.x * out_stride] = best.i;
}

// ============================================================================
// Legacy standalone entry points preserved for unit test ABI compatibility
// ============================================================================

// grid [rows], block 256: out[r] = table[ids[r * id_stride]]
extern "C" __global__ void kern_embedding_rows_i64_bf16(
    const long long* __restrict__ ids, int id_stride,
    const __nv_bfloat16* __restrict__ table, __nv_bfloat16* __restrict__ out,
    int hidden) {
  long long row = ids[(long long)blockIdx.x * id_stride];
  const __nv_bfloat16* src = table + row * hidden;
  __nv_bfloat16* dst = out + (long long)blockIdx.x * hidden;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    dst[j] = src[j];
  }
}

// grid [rows, NB], block 1024
extern "C" __global__ void kern_argmax_rows_partial_bf16(
    const __nv_bfloat16* __restrict__ logits, long long row_stride,
    float* __restrict__ pmax, int* __restrict__ pidx, int n) {
  int nb = gridDim.y;
  int chunk = (n + nb - 1) / nb;
  int lo = blockIdx.y * chunk;
  int hi = min(lo + chunk, n);
  const __nv_bfloat16* row = logits + (long long)blockIdx.x * row_stride;
  Pair best = {-__builtin_inff(), INT_MAX};
  for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) {
    float v = __bfloat162float(row[j]);
    if (isnan(v)) v = -__builtin_inff();
    best = pick(best, {v, j});
  }
  best = block_reduce<1024>(best);
  if (threadIdx.x == 0) {
    pmax[blockIdx.x * nb + blockIdx.y] = best.v;
    pidx[blockIdx.x * nb + blockIdx.y] = best.i;
  }
}

// grid [rows], block 64 (= NB)
extern "C" __global__ void kern_argmax_rows_final_i64(
    const float* __restrict__ pmax, const int* __restrict__ pidx,
    long long* __restrict__ out, int out_stride, int nb) {
  Pair best = {-__builtin_inff(), INT_MAX};
  if (threadIdx.x < nb) {
    best = {pmax[blockIdx.x * nb + threadIdx.x],
            pidx[blockIdx.x * nb + threadIdx.x]};
  }
  best = block_reduce<64>(best);
  if (threadIdx.x == 0) out[(long long)blockIdx.x * out_stride] = best.i;
}

// ============================================================================
// Step 2: M=8 Dynamic EAGLE-2 Beam Tree (W=2, K=3) inside Inkling2MarkovHead
// Reuses the 100% L2-resident FP8 fold_weight (49 MiB) N=8 Tensor Core MMA tile.
// For W=2, beam 0 & beam 1 of the same seq share the exact same base_logits load!
// ============================================================================

__device__ static __forceinline__ float mk_round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ static __forceinline__ bool mk_better(Pair a, Pair b) {
  return (a.v > b.v) || (a.v == b.v && a.i < b.i);
}

struct Top3Lse {
  Pair t[3];
  float m;
  float s;
};

__device__ static __forceinline__ Top3Lse top3_init() {
  Top3Lse r;
  r.t[0] = {-__builtin_inff(), INT_MAX};
  r.t[1] = {-__builtin_inff(), INT_MAX};
  r.t[2] = {-__builtin_inff(), INT_MAX};
  r.m = -__builtin_inff();
  r.s = 0.0f;
  return r;
}

__device__ static __forceinline__ void top3_insert(Top3Lse& acc, Pair cur) {
  if (cur.i == INT_MAX) return;
  if (mk_better(cur, acc.t[0])) {
    acc.t[2] = acc.t[1];
    acc.t[1] = acc.t[0];
    acc.t[0] = cur;
  } else if (mk_better(cur, acc.t[1])) {
    acc.t[2] = acc.t[1];
    acc.t[1] = cur;
  } else if (mk_better(cur, acc.t[2])) {
    acc.t[2] = cur;
  }
}

__device__ static __forceinline__ void top3_update(Top3Lse& acc, float y, int v) {
  if (isnan(y)) y = -__builtin_inff();
  if (y > -__builtin_inff()) {
    top3_insert(acc, {y, v});
    if (acc.m == -__builtin_inff()) {
      acc.m = y;
      acc.s = 1.0f;
    } else if (y > acc.m) {
      acc.s = acc.s * __expf(acc.m - y) + 1.0f;
      acc.m = y;
    } else {
      acc.s += __expf(y - acc.m);
    }
  }
}

__device__ static __forceinline__ Top3Lse top3_merge(Top3Lse a, const Top3Lse& b) {
  top3_insert(a, b.t[0]);
  top3_insert(a, b.t[1]);
  top3_insert(a, b.t[2]);
  if (b.m > -__builtin_inff()) {
    if (a.m == -__builtin_inff()) {
      a.m = b.m;
      a.s = b.s;
    } else {
      float mn = fmaxf(a.m, b.m);
      a.s = a.s * __expf(a.m - mn) + b.s * __expf(b.m - mn);
      a.m = mn;
    }
  }
  return a;
}

__device__ static __forceinline__ Top3Lse top3_shfl_down(Top3Lse x, int off) {
  Top3Lse o;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    o.t[k].v = __shfl_down_sync(0xffffffffu, x.t[k].v, off);
    o.t[k].i = __shfl_down_sync(0xffffffffu, x.t[k].i, off);
  }
  o.m = __shfl_down_sync(0xffffffffu, x.m, off);
  o.s = __shfl_down_sync(0xffffffffu, x.s, off);
  return o;
}

// 1. Beam state concat: Grid [seqs, W_cur, 1], Block [256, 1, 1]
extern "C" __global__ __launch_bounds__(256) void kern_markov_beam_state_concat(
    __nv_bfloat16* __restrict__ beam_state,        // [seqs, 2, 256]
    const long long* __restrict__ anchor,          // [seqs]
    const long long* __restrict__ beam_prev,       // [seqs, 2]
    const __nv_bfloat16* __restrict__ table,       // [vocab, 256]
    __nv_bfloat16* __restrict__ beam_in,           // [seqs * W_cur, 512]
    float* __restrict__ beam_cum_logp,             // [seqs, 2]
    int* __restrict__ beam_cand_idx,               // [seqs, 2]
    int step,
    int w_cur) {
  const int seq = blockIdx.x;
  const int w = blockIdx.y;
  const int c = threadIdx.x;  // 0..255
  const int row = seq * w_cur + w;

  if (step == 0) {
    // Initialize state=0 for both beam slots and root metadata
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
    beam_state[(static_cast<long long>(seq) * 2 + 0) * 256 + c] = zero;
    beam_state[(static_cast<long long>(seq) * 2 + 1) * 256 + c] = zero;
    if (c == 0) {
      beam_cum_logp[seq * 2 + 0] = 0.0f;
      beam_cum_logp[seq * 2 + 1] = -1e30f;
      beam_cand_idx[seq * 2 + 0] = -1;
      beam_cand_idx[seq * 2 + 1] = -1;
    }
    const long long tok = anchor[seq];
    beam_in[static_cast<long long>(row) * 512 + c] = zero;
    beam_in[static_cast<long long>(row) * 512 + 256 + c] = table[tok * 256 + c];
  } else {
    const long long tok = beam_prev[seq * 2 + w];
    beam_in[static_cast<long long>(row) * 512 + c] =
        beam_state[(static_cast<long long>(seq) * 2 + w) * 256 + c];
    beam_in[static_cast<long long>(row) * 512 + 256 + c] = table[tok * 256 + c];
  }
}

// 2. Beam Markov gate add: Grid [seqs, W_cur, 1], Block [256, 1, 1]
extern "C" __global__ __launch_bounds__(256) void kern_markov_beam_gate_add(
    const float* __restrict__ ctx,                 // [seqs, 7, 768]
    const float* __restrict__ state_part,          // [seqs * W_cur, 768]
    const __nv_bfloat16* __restrict__ beam_state,  // [seqs, 2, 256]
    __nv_bfloat16* __restrict__ beam_state_next,   // [seqs, 2, 256]
    __nv_bfloat16* __restrict__ beam_latent,       // [seqs * W_cur, 256]
    int step,
    int w_cur) {
  const int seq = blockIdx.x;
  const int w = blockIdx.y;
  const int c = threadIdx.x;  // 0..255
  const int row = seq * w_cur + w;

  const float* ctx_base = ctx + (static_cast<long long>(seq) * 7 + step) * 768 + c;
  const float* sp_base = state_part + static_cast<long long>(row) * 768 + c;

  const float gate_raw = mk_round_bf16(ctx_base[0] + sp_base[0]);
  const float cand_raw = mk_round_bf16(ctx_base[256] + sp_base[256]);
  const float out_raw = mk_round_bf16(ctx_base[512] + sp_base[512]);

  const float st = __bfloat162float(beam_state[(static_cast<long long>(seq) * 2 + w) * 256 + c]);
  const float gate = mk_round_bf16(1.0f / (1.0f + expf(-gate_raw)));
  const float cand = mk_round_bf16(tanhf(cand_raw));
  const float keep = mk_round_bf16(gate * st);
  const float upd = mk_round_bf16(mk_round_bf16(1.0f - gate) * cand);

  beam_state_next[(static_cast<long long>(seq) * 2 + w) * 256 + c] = __float2bfloat16_rn(keep + upd);
  beam_latent[static_cast<long long>(row) * 256 + c] = __float2bfloat16_rn(tanhf(out_raw));
}

// 3. L2-resident FP8 fold_proj + softcap + top-3 + online LSE partial (chunk of <= 8 rows)
__device__ static __forceinline__ void markov_tc_chunk8_fp8_top3(
    const __nv_bfloat16* __restrict__ latent,      // [n_r, 256]
    const uint8_t* __restrict__ fold_weight_fp8,   // [vocab_padded, 256]
    const float* __restrict__ fold_scale,          // [vocab_padded]
    const __nv_bfloat16* __restrict__ fold_bias,   // [vocab_padded]
    const __nv_bfloat16* __restrict__ base_logits, // [seqs, num_steps, vocab_padded]
    float* __restrict__ out_topv,                  // [n_r, gridDim.x, 3]
    int* __restrict__ out_topi,                    // [n_r, gridDim.x, 3]
    float* __restrict__ out_lse_m,                 // [n_r, gridDim.x]
    float* __restrict__ out_lse_s,                 // [n_r, gridDim.x]
    int r0,
    int n_r,
    int w_cur,
    int step,
    float softcap,
    int vocab_padded,
    int vocab_unpadded,
    int num_steps,
    uint8_t s_w[kMarkovWarps][16][kSmemStrideFp8],
    Top3Lse s_res[kMarkovWarps][8]) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;

  const uint64_t pol_first = make_policy_evict_first();
  const uint64_t pol_last = make_policy_evict_last();

  uint32_t lb0[16], lb1[16];
  if (gid < n_r) {
    const __nv_bfloat16* lrow = latent + static_cast<long long>(gid) * 256;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      int kc = ks * 16;
      lb0[ks] = *reinterpret_cast<const uint32_t*>(lrow + kc + 2 * tid4);
      lb1[ks] = *reinterpret_cast<const uint32_t*>(lrow + kc + 8 + 2 * tid4);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      lb0[ks] = 0u;
      lb1[ks] = 0u;
    }
  }

  const int total_tiles = (vocab_unpadded + 15) >> 4;
  const int t_lo = (cta * total_tiles) / n_ctas;
  const int t_hi = ((cta + 1) * total_tiles) / n_ctas;
  const float inv_softcap = 1.0f / softcap;

  const int s0 = 2 * tid4;
  const int s1 = 2 * tid4 + 1;
  const bool has_s0 = (s0 < n_r);
  const bool has_s1 = (s1 < n_r);
  const int seq0 = (r0 + s0) / w_cur;
  const int seq1 = (r0 + s1) / w_cur;
  const bool share_base = has_s0 && has_s1 && (seq0 == seq1);
  const __nv_bfloat16* base_s0 =
      has_s0 ? (base_logits + (static_cast<long long>(seq0) * num_steps + step) * vocab_padded) : nullptr;
  const __nv_bfloat16* base_s1 =
      has_s1 ? (base_logits + (static_cast<long long>(seq1) * num_steps + step) * vocab_padded) : nullptr;

  Top3Lse acc0 = top3_init();
  Top3Lse acc1 = top3_init();

  const int lr = lane >> 2;
  const int lc = (lane & 3) * 16;

  auto eval_and_acc = [&](Top3Lse& acc, float dot, float fb, float base, int v) {
    float sb = __bfloat162float(__float2bfloat16_rn(dot));
    float bias_bf = __bfloat162float(__float2bfloat16_rn(sb + fb));
    float x = __bfloat162float(__float2bfloat16_rn(base + bias_bf));
    float y = __bfloat162float(__float2bfloat16_rn(softcap * tanh_approx_f32(x * inv_softcap)));
    top3_update(acc, y, v);
  };

  for (int tile = t_lo + warp_id; tile < t_hi; tile += kMarkovWarps) {
    const int v0 = tile * 16;
    const bool full_tile = (v0 + 16 <= vocab_unpadded);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll
    for (int kc64 = 0; kc64 < 4; ++kc64) {
      const int k_base = kc64 * 64;
      if (full_tile) {
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
          int r = rg * 8 + lr;
          const uint4* wptr = reinterpret_cast<const uint4*>(
              fold_weight_fp8 + static_cast<long long>(v0 + r) * 256 + k_base + lc);
          *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = ld_u4_policy(wptr, pol_last);
        }
      } else {
#pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
          int r = rg * 8 + lr;
          if (v0 + r < vocab_unpadded) {
            const uint4* wptr = reinterpret_cast<const uint4*>(
                fold_weight_fp8 + static_cast<long long>(v0 + r) * 256 + k_base + lc);
            *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = ld_u4_policy(wptr, pol_last);
          } else {
            *reinterpret_cast<uint4*>(&s_w[warp_id][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncwarp();

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int lk = ks * 16;
        int gk = kc64 * 4 + ks;
        uint32_t a0 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid][lk + 2 * tid4]));
        uint32_t a1 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid + 8][lk + 2 * tid4]));
        uint32_t a2 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid][lk + 8 + 2 * tid4]));
        uint32_t a3 = cvt_e4m3x2_to_bf16x2_mk(*reinterpret_cast<const uint16_t*>(&s_w[warp_id][gid + 8][lk + 8 + 2 * tid4]));
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, lb0[gk], lb1[gk]);
      }
      __syncwarp();
    }

    const int va = v0 + gid;
    const int vb = v0 + gid + 8;
    if (va < vocab_unpadded) {
      float sa = ld_f32_evict_last(fold_scale + va, pol_last);
      float fba = ld_bf16_evict_first(fold_bias + va, pol_first);
      if (share_base) {
        float bva = ld_bf16_evict_first(base_s0 + va, pol_first);
        eval_and_acc(acc0, d0 * sa, fba, bva, va);
        eval_and_acc(acc1, d1 * sa, fba, bva, va);
      } else {
        if (has_s0) eval_and_acc(acc0, d0 * sa, fba, ld_bf16_evict_first(base_s0 + va, pol_first), va);
        if (has_s1) eval_and_acc(acc1, d1 * sa, fba, ld_bf16_evict_first(base_s1 + va, pol_first), va);
      }
    }
    if (vb < vocab_unpadded) {
      float sb = ld_f32_evict_last(fold_scale + vb, pol_last);
      float fbb = ld_bf16_evict_first(fold_bias + vb, pol_first);
      if (share_base) {
        float bvb = ld_bf16_evict_first(base_s0 + vb, pol_first);
        eval_and_acc(acc0, d2 * sb, fbb, bvb, vb);
        eval_and_acc(acc1, d3 * sb, fbb, bvb, vb);
      } else {
        if (has_s0) eval_and_acc(acc0, d2 * sb, fbb, ld_bf16_evict_first(base_s0 + vb, pol_first), vb);
        if (has_s1) eval_and_acc(acc1, d3 * sb, fbb, ld_bf16_evict_first(base_s1 + vb, pol_first), vb);
      }
    }
  }

#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    acc0 = top3_merge(acc0, top3_shfl_down(acc0, off));
    acc1 = top3_merge(acc1, top3_shfl_down(acc1, off));
  }
  if (gid == 0) {
    if (has_s0) s_res[warp_id][s0] = acc0;
    if (has_s1) s_res[warp_id][s1] = acc1;
  }
  __syncthreads();

  if (warp_id == 0) {
    for (int r = 0; r < n_r; ++r) {
      Top3Lse p = (lane < kMarkovWarps) ? s_res[lane][r] : top3_init();
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        p = top3_merge(p, top3_shfl_down(p, off));
      }
      if (lane == 0) {
        const long long base_idx = static_cast<long long>(r) * n_ctas + cta;
        out_lse_m[base_idx] = p.m;
        out_lse_s[base_idx] = p.s;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          out_topv[base_idx * 3 + k] = p.t[k].v;
          out_topi[base_idx * 3 + k] = p.t[k].i;
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_fp8_top3_lse_partial(
    const __nv_bfloat16* __restrict__ latent,
    const uint8_t* __restrict__ fold_weight_fp8,
    const float* __restrict__ fold_scale,
    const __nv_bfloat16* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ base_logits,
    float* __restrict__ out_topv,
    int* __restrict__ out_topi,
    float* __restrict__ out_lse_m,
    float* __restrict__ out_lse_s,
    int seqs,
    int w_cur,
    int step,
    float softcap,
    int vocab_padded,
    int vocab_unpadded,
    int num_steps) {
  __shared__ __align__(16) uint8_t s_w[kMarkovWarps][16][kSmemStrideFp8];
  __shared__ Top3Lse s_res[kMarkovWarps][8];

  const int total_rows = seqs * w_cur;
  for (int r0 = 0; r0 < total_rows; r0 += 8) {
    const int n_r = min(8, total_rows - r0);
    markov_tc_chunk8_fp8_top3(
        latent + static_cast<long long>(r0) * 256,
        fold_weight_fp8,
        fold_scale,
        fold_bias,
        base_logits,
        out_topv + static_cast<long long>(r0) * gridDim.x * 3,
        out_topi + static_cast<long long>(r0) * gridDim.x * 3,
        out_lse_m + static_cast<long long>(r0) * gridDim.x,
        out_lse_s + static_cast<long long>(r0) * gridDim.x,
        r0, n_r, w_cur, step, softcap, vocab_padded, vocab_unpadded, num_steps, s_w, s_res);
    if (r0 + 8 < total_rows) __syncthreads();
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
}

// 4. PDL-chained beam step finalize: merges 220 CTAs, appends candidates, selects next W=2 beams & copies states.
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256) void kern_markov_beam_step_finalize(
    const float* __restrict__ in_topv,             // [seqs * W_cur, nb, 3]
    const int* __restrict__ in_topi,               // [seqs * W_cur, nb, 3]
    const float* __restrict__ in_lse_m,            // [seqs * W_cur, nb]
    const float* __restrict__ in_lse_s,            // [seqs * W_cur, nb]
    const __nv_bfloat16* __restrict__ beam_state_next,  // [seqs, 2, 256]
    __nv_bfloat16* __restrict__ beam_state,        // [seqs, 2, 256]
    long long* __restrict__ beam_prev,             // [seqs, 2]
    float* __restrict__ beam_cum_logp,             // [seqs, 2]
    int* __restrict__ beam_cand_idx,               // [seqs, 2]
    long long* __restrict__ cand_tok,              // [seqs, 40]
    int* __restrict__ cand_parent,                 // [seqs, 40]
    int* __restrict__ cand_depth,                  // [seqs, 40]
    float* __restrict__ cand_logp,                 // [seqs, 40]
    int step,
    int w_cur,
    int nb) {
  asm volatile("griddepcontrol.wait;\n" ::);
  const int seq = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ Top3Lse s_warp[8];
  __shared__ Top3Lse s_beam_out[2];
  __shared__ int s_chosen_src_w[2];

  for (int w = 0; w < w_cur; ++w) {
    const int row = seq * w_cur + w;
    Top3Lse x = top3_init();
    if (tid < nb) {
      const long long base = static_cast<long long>(row) * nb + tid;
      x.m = in_lse_m[base];
      x.s = in_lse_s[base];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        x.t[k].v = in_topv[base * 3 + k];
        x.t[k].i = in_topi[base * 3 + k];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      x = top3_merge(x, top3_shfl_down(x, off));
    }
    if (lane == 0) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
      Top3Lse r = (lane < 8) ? s_warp[lane] : top3_init();
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        r = top3_merge(r, top3_shfl_down(r, off));
      }
      if (lane == 0) s_beam_out[w] = r;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int cand_base = seq * 40;
    const int step_off = (step == 0) ? 0 : (3 + (step - 1) * 6);
    float child_lp[6];
    long long child_tok[6];
    int child_cidx[6];
    int child_src_w[6];
    int n_children = 0;

    for (int w = 0; w < w_cur; ++w) {
      const float p_cum = beam_cum_logp[seq * 2 + w];
      const int p_cidx = beam_cand_idx[seq * 2 + w];
      const Top3Lse& res = s_beam_out[w];
      const float lse = (res.m > -__builtin_inff() && res.s > 0.0f) ? (res.m + logf(res.s)) : 0.0f;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int cslot = step_off + w * 3 + k;
        const int tok_i = (res.t[k].i == INT_MAX) ? 0 : res.t[k].i;
        float lp = (res.t[k].i == INT_MAX) ? -1e30f : (p_cum + (res.t[k].v - lse));
        if (isnan(lp) || lp < -1e30f) lp = -1e30f;
        cand_tok[cand_base + cslot] = static_cast<long long>(tok_i);
        cand_parent[cand_base + cslot] = p_cidx;
        cand_depth[cand_base + cslot] = step + 1;
        cand_logp[cand_base + cslot] = lp;

        child_lp[n_children] = lp;
        child_tok[n_children] = static_cast<long long>(tok_i);
        child_cidx[n_children] = cslot;
        child_src_w[n_children] = w;
        ++n_children;
      }
    }

    // Pick top-2 distinct children by cumulative log-prob for next step's W=2 beams
    int best0 = 0, best1 = 1;
    if (child_lp[1] > child_lp[0]) { best0 = 1; best1 = 0; }
    for (int i = 2; i < n_children; ++i) {
      if (child_lp[i] > child_lp[best0]) {
        best1 = best0;
        best0 = i;
      } else if (child_lp[i] > child_lp[best1]) {
        best1 = i;
      }
    }
    const int pick_idx[2] = {best0, best1};
    for (int nw = 0; nw < 2; ++nw) {
      const int ci = pick_idx[nw];
      beam_prev[seq * 2 + nw] = child_tok[ci];
      beam_cum_logp[seq * 2 + nw] = child_lp[ci];
      beam_cand_idx[seq * 2 + nw] = child_cidx[ci];
      s_chosen_src_w[nw] = child_src_w[ci];
    }
  }
  __syncthreads();

  // Gather winning beam states into beam_state[seq, 0..1, tid]
  if (step < 6) {
    beam_state[(static_cast<long long>(seq) * 2 + 0) * 256 + tid] =
        beam_state_next[(static_cast<long long>(seq) * 2 + s_chosen_src_w[0]) * 256 + tid];
    beam_state[(static_cast<long long>(seq) * 2 + 1) * 256 + tid] =
        beam_state_next[(static_cast<long long>(seq) * 2 + s_chosen_src_w[1]) * 256 + tid];
  }
}

// 5. Build M=8 prefix-closed topological tree from 39 candidates in single warp.
// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ __launch_bounds__(32) void kern_markov_build_tree_m8(
    const long long* __restrict__ anchor,          // [seqs]
    const long long* __restrict__ positions,       // [tokens]
    const long long* __restrict__ cand_tok,        // [seqs, 40]
    const int* __restrict__ cand_parent,           // [seqs, 40]
    const int* __restrict__ cand_depth,            // [seqs, 40]
    const float* __restrict__ cand_logp,           // [seqs, 40]
    long long* __restrict__ verify_ids,            // [tokens]
    int* __restrict__ tree_parent,                 // [seqs, 8]
    int* __restrict__ tree_depth,                  // [seqs, 8]
    unsigned long long* __restrict__ tree_mask,    // [seqs]
    long long* __restrict__ tree_pos) {            // [tokens]
  if (threadIdx.x != 0) return;
  const int seq = blockIdx.x;
  const int cbase = seq * 40;
  const int base = seq << 3;
  constexpr int kNumCands = 39;

  bool picked[40];
  for (int i = 0; i < kNumCands; ++i) picked[i] = false;

  int sel[7];
  // Greedy frontier selection: guaranteed 100% prefix-closed connected tree!
  for (int k = 0; k < 7; ++k) {
    int best_i = -1;
    float best_lp = -1e35f;
    int best_dep = 99;
    for (int i = 0; i < kNumCands; ++i) {
      if (picked[i]) continue;
      const int p = cand_parent[cbase + i];
      if (p >= 0 && !picked[p]) continue;
      float lp = cand_logp[cbase + i];
      if (isnan(lp)) lp = -1e30f;
      const int dep = cand_depth[cbase + i];
      if (best_i < 0 || lp > best_lp || (lp == best_lp && dep < best_dep)) {
        best_i = i;
        best_lp = lp;
        best_dep = dep;
      }
    }
    picked[best_i] = true;
    sel[k] = best_i;
  }

  // Insertion sort sel[0..6] by (depth asc, logp desc) -> topological order (parent < child)!
  for (int i = 1; i < 7; ++i) {
    int key = sel[i];
    int kd = cand_depth[cbase + key];
    float klp = cand_logp[cbase + key];
    int j = i - 1;
    while (j >= 0) {
      int jd = cand_depth[cbase + sel[j]];
      float jlp = cand_logp[cbase + sel[j]];
      if (jd > kd || (jd == kd && jlp < klp)) {
        sel[j + 1] = sel[j];
        --j;
      } else {
        break;
      }
    }
    sel[j + 1] = key;
  }

  // Map cand_idx -> tree slot (1..7)
  int cand_to_slot[40];
  for (int i = 0; i < kNumCands; ++i) cand_to_slot[i] = -1;
  for (int s = 0; s < 7; ++s) cand_to_slot[sel[s]] = s + 1;

  const long long anchor_pos = positions[base];
  verify_ids[base + 0] = anchor[seq];
  tree_parent[base + 0] = -1;
  tree_depth[base + 0] = 0;
  tree_pos[base + 0] = anchor_pos;

  int local_parent[8];
  local_parent[0] = -1;
  for (int s = 0; s < 7; ++s) {
    const int ci = sel[s];
    const int p_ci = cand_parent[cbase + ci];
    const int p_slot = (p_ci < 0) ? 0 : cand_to_slot[p_ci];
    const int dep = cand_depth[cbase + ci];
    verify_ids[base + s + 1] = cand_tok[cbase + ci];
    tree_parent[base + s + 1] = p_slot;
    tree_depth[base + s + 1] = dep;
    tree_pos[base + s + 1] = anchor_pos + static_cast<long long>(dep);
    local_parent[s + 1] = p_slot;
  }

  unsigned long long mask = 0ULL;
  for (int row = 0; row < 8; ++row) {
    int cur = row;
    while (cur >= 0) {
      mask |= (1ULL << (row * 8 + cur));
      cur = local_parent[cur];
    }
  }
  tree_mask[seq] = mask;
}

// ===========================================================================
// Top-16 Truncated Lossless Tree Rejection Sampling (KERN_REJ_MODE=top16_tree)
// - Greedy (temperature[seq] <= 0): bit-identical to kern_markov_beam_step_finalize
//   and kern_markov_build_tree_m8.
// - Stochastic (temperature[seq] > 0): extracts exact global Top-16 from the
//   220x3=660 partial CTA candidates (0 changes to hot FP8 MMA kernel), builds
//   temperature/top_k/top_p/min_p normalized FP32 q_top16, stores into
//   beam_q_ids/beam_q_probs[seq, qslot, 0..15], and samples up to 3 distinct
//   children without replacement via independent Philox4x32-10 RNG.
// ===========================================================================

__device__ static __forceinline__ uint4 mk_philox4x32_10(uint4 ctr, uint2 key) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint32_t hi0 = __umulhi(kM0, ctr.x);
    uint32_t lo0 = kM0 * ctr.x;
    uint32_t hi1 = __umulhi(kM1, ctr.z);
    uint32_t lo1 = kM1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kW0;
    key.y += kW1;
  }
  return ctr;
}

__device__ static __forceinline__ double mk_u32_to_u01(uint32_t r) {
  return (static_cast<double>(r) + 0.5) * (1.0 / 4294967296.0);
}

// 4b. PDL-chained beam step finalize with Top-16 lossless stochastic draft sampling.
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256) void kern_markov_beam_step_finalize_rej(
    const float* __restrict__ in_topv,             // [seqs * W_cur, nb, 3]
    const int* __restrict__ in_topi,               // [seqs * W_cur, nb, 3]
    const float* __restrict__ in_lse_m,            // [seqs * W_cur, nb]
    const float* __restrict__ in_lse_s,            // [seqs * W_cur, nb]
    const __nv_bfloat16* __restrict__ beam_state_next,  // [seqs, 2, 256]
    __nv_bfloat16* __restrict__ beam_state,        // [seqs, 2, 256]
    long long* __restrict__ beam_prev,             // [seqs, 2]
    float* __restrict__ beam_cum_logp,             // [seqs, 2]
    int* __restrict__ beam_cand_idx,               // [seqs, 2]
    long long* __restrict__ cand_tok,              // [seqs, 40]
    int* __restrict__ cand_parent,                 // [seqs, 40]
    int* __restrict__ cand_depth,                  // [seqs, 40]
    float* __restrict__ cand_logp,                 // [seqs, 40]
    int* __restrict__ cand_sib_rank,               // [seqs, 40]
    int* __restrict__ cand_child_qslot,            // [seqs, 40]
    int* __restrict__ beam_q_ids,                  // [seqs, 13, 16]
    float* __restrict__ beam_q_probs,              // [seqs, 13, 16]
    const float* __restrict__ temperature,         // [seqs]
    const int* __restrict__ top_k,                 // [seqs]
    const float* __restrict__ top_p,               // [seqs]
    const float* __restrict__ min_p,               // [seqs]
    const long long* __restrict__ seed,            // [seqs]
    const int* __restrict__ lengths,               // [seqs]
    int step,
    int w_cur,
    int nb,
    int chain_only) {
  asm volatile("griddepcontrol.wait;\n" ::);
  const int seq = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float temp = temperature[seq];
  const bool stochastic = (temp > 0.0f);

  __shared__ int s_chosen_src_w[2];

  if (!stochastic) {
    // Greedy path: 100% bit-identical to kern_markov_beam_step_finalize.
    __shared__ Top3Lse s_warp[8];
    __shared__ Top3Lse s_beam_out[2];

    for (int w = 0; w < w_cur; ++w) {
      const int row = seq * w_cur + w;
      Top3Lse x = top3_init();
      if (tid < nb) {
        const long long base = static_cast<long long>(row) * nb + tid;
        x.m = in_lse_m[base];
        x.s = in_lse_s[base];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          x.t[k].v = in_topv[base * 3 + k];
          x.t[k].i = in_topi[base * 3 + k];
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        x = top3_merge(x, top3_shfl_down(x, off));
      }
      if (lane == 0) s_warp[warp] = x;
      __syncthreads();
      if (warp == 0) {
        Top3Lse r = (lane < 8) ? s_warp[lane] : top3_init();
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          r = top3_merge(r, top3_shfl_down(r, off));
        }
        if (lane == 0) s_beam_out[w] = r;
      }
      __syncthreads();
    }

    if (tid == 0) {
      const int cand_base = seq * 40;
      const int step_off = (step == 0) ? 0 : (3 + (step - 1) * 6);
      float child_lp[6];
      long long child_tok[6];
      int child_cidx[6];
      int child_src_w[6];
      int n_children = 0;

      for (int w = 0; w < w_cur; ++w) {
        const int qslot = (step == 0) ? 0 : (1 + (step - 1) * 2 + w);
        const int q_off = (seq * 13 + qslot) * 16;
        for (int k = 0; k < 16; ++k) {
          beam_q_ids[q_off + k] = -1;
          beam_q_probs[q_off + k] = 0.0f;
        }
        const float p_cum = beam_cum_logp[seq * 2 + w];
        const int p_cidx = beam_cand_idx[seq * 2 + w];
        const Top3Lse& res = s_beam_out[w];
        const float lse = (res.m > -__builtin_inff() && res.s > 0.0f) ? (res.m + logf(res.s)) : 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int cslot = step_off + w * 3 + k;
          const int tok_i = (res.t[k].i == INT_MAX) ? 0 : res.t[k].i;
          float lp = (res.t[k].i == INT_MAX) ? -1e30f : (p_cum + (res.t[k].v - lse));
          if (isnan(lp) || lp < -1e30f) lp = -1e30f;
          cand_tok[cand_base + cslot] = static_cast<long long>(tok_i);
          cand_parent[cand_base + cslot] = p_cidx;
          cand_depth[cand_base + cslot] = step + 1;
          cand_logp[cand_base + cslot] = lp;
          cand_sib_rank[cand_base + cslot] = k;
          cand_child_qslot[cand_base + cslot] = -1;

          child_lp[n_children] = lp;
          child_tok[n_children] = static_cast<long long>(tok_i);
          child_cidx[n_children] = cslot;
          child_src_w[n_children] = w;
          ++n_children;
        }
      }

      int best0 = 0, best1 = 1;
      if (child_lp[1] > child_lp[0]) { best0 = 1; best1 = 0; }
      for (int i = 2; i < n_children; ++i) {
        if (child_lp[i] > child_lp[best0]) {
          best1 = best0;
          best0 = i;
        } else if (child_lp[i] > child_lp[best1]) {
          best1 = i;
        }
      }
      const int pick_idx[2] = {best0, best1};
      for (int nw = 0; nw < 2; ++nw) {
        const int ci = pick_idx[nw];
        beam_prev[seq * 2 + nw] = child_tok[ci];
        beam_cum_logp[seq * 2 + nw] = child_lp[ci];
        beam_cand_idx[seq * 2 + nw] = child_cidx[ci];
        if (step < 6) {
          cand_child_qslot[cand_base + child_cidx[ci]] = 1 + step * 2 + nw;
        }
        s_chosen_src_w[nw] = child_src_w[ci];
      }
    }
    __syncthreads();
  } else {
    // Stochastic path: register-resident global Top-16 + exact global LSE from nb*3=660 partial candidates.
    __shared__ float s_wmax_v[8];
    __shared__ int s_wmax_i[8];
    __shared__ int s_wmax_t[8];
    __shared__ int s_wmax_s[8];
    __shared__ float s_wlse_m[8];
    __shared__ float s_wlse_s[8];
    __shared__ int s_pick_tid;
    __shared__ int s_pick_slot;
    __shared__ float s_top16_v[2][16];
    __shared__ int s_top16_i[2][16];
    __shared__ float s_beam_lse[2];

    const int n_cand = min(nb * 3, 660);
    for (int w = 0; w < w_cur; ++w) {
      const int row = seq * w_cur + w;

      // 1. Exact global LSE merge across nb=220 CTAs
      float lm = -__builtin_inff();
      float ls = 0.0f;
      if (tid < nb) {
        const long long bidx = static_cast<long long>(row) * nb + tid;
        lm = in_lse_m[bidx];
        ls = in_lse_s[bidx];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffffu, lm, off);
        float os = __shfl_down_sync(0xffffffffu, ls, off);
        if (om > -__builtin_inff()) {
          if (lm == -__builtin_inff()) {
            lm = om;
            ls = os;
          } else if (om > lm) {
            ls = ls * __expf(lm - om) + os;
            lm = om;
          } else {
            ls = ls + os * __expf(om - lm);
          }
        }
      }
      if (lane == 0) {
        s_wlse_m[warp] = lm;
        s_wlse_s[warp] = ls;
      }
      __syncthreads();
      if (warp == 0) {
        float rm = (lane < 8) ? s_wlse_m[lane] : -__builtin_inff();
        float rs = (lane < 8) ? s_wlse_s[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          float om = __shfl_down_sync(0xffffffffu, rm, off);
          float os = __shfl_down_sync(0xffffffffu, rs, off);
          if (om > -__builtin_inff()) {
            if (rm == -__builtin_inff()) {
              rm = om;
              rs = os;
            } else if (om > rm) {
              rs = rs * __expf(rm - om) + os;
              rm = om;
            } else {
              rs = rs + os * __expf(om - rm);
            }
          }
        }
        if (lane == 0) {
          s_beam_lse[w] = (rm > -__builtin_inff() && rs > 0.0f) ? (rm + logf(rs)) : 0.0f;
        }
      }

      // 2. Load up to 3 candidates per thread directly into registers (0 SMEM array!)
      const long long row_off = static_cast<long long>(row) * nb * 3;
      float lv[3] = {-__builtin_inff(), -__builtin_inff(), -__builtin_inff()};
      int li[3] = {INT_MAX, INT_MAX, INT_MAX};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const int idx = tid + c * 256;
        if (idx < n_cand) {
          const int ti = in_topi[row_off + idx];
          const float tv = in_topv[row_off + idx];
          if (ti != INT_MAX && ti >= 0 && !isnan(tv)) {
            lv[c] = tv;
            li[c] = ti;
          }
        }
      }

      for (int r = 0; r < 16; ++r) {
        float bv = lv[0];
        int bi = li[0];
        int bs = 0;
        if (lv[1] > bv || (lv[1] == bv && li[1] < bi)) { bv = lv[1]; bi = li[1]; bs = 1; }
        if (lv[2] > bv || (lv[2] == bv && li[2] < bi)) { bv = lv[2]; bi = li[2]; bs = 2; }
        int bt = tid;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          float ov = __shfl_down_sync(0xffffffffu, bv, off);
          int oi = __shfl_down_sync(0xffffffffu, bi, off);
          int ot = __shfl_down_sync(0xffffffffu, bt, off);
          int os = __shfl_down_sync(0xffffffffu, bs, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov; bi = oi; bt = ot; bs = os;
          }
        }
        if (lane == 0) {
          s_wmax_v[warp] = bv;
          s_wmax_i[warp] = bi;
          s_wmax_t[warp] = bt;
          s_wmax_s[warp] = bs;
        }
        __syncthreads();
        if (warp == 0) {
          float rv = (lane < 8) ? s_wmax_v[lane] : -__builtin_inff();
          int ri = (lane < 8) ? s_wmax_i[lane] : INT_MAX;
          int rt = (lane < 8) ? s_wmax_t[lane] : -1;
          int rs = (lane < 8) ? s_wmax_s[lane] : -1;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, rv, off);
            int oi = __shfl_down_sync(0xffffffffu, ri, off);
            int ot = __shfl_down_sync(0xffffffffu, rt, off);
            int os = __shfl_down_sync(0xffffffffu, rs, off);
            if (ov > rv || (ov == rv && oi < ri)) {
              rv = ov; ri = oi; rt = ot; rs = os;
            }
          }
          if (lane == 0) {
            if (rt >= 0 && ri != INT_MAX) {
              s_top16_v[w][r] = rv;
              s_top16_i[w][r] = ri;
              s_pick_tid = rt;
              s_pick_slot = rs;
            } else {
              s_top16_v[w][r] = -__builtin_inff();
              s_top16_i[w][r] = -1;
              s_pick_tid = -1;
              s_pick_slot = -1;
            }
          }
        }
        __syncthreads();
        if (tid == s_pick_tid) {
          if (s_pick_slot == 0) { lv[0] = -__builtin_inff(); li[0] = INT_MAX; }
          else if (s_pick_slot == 1) { lv[1] = -__builtin_inff(); li[1] = INT_MAX; }
          else if (s_pick_slot == 2) { lv[2] = -__builtin_inff(); li[2] = INT_MAX; }
        }
      }
    }

    if (tid == 0) {
      const int cand_base = seq * 40;
      const int step_off = (step == 0) ? 0 : (3 + (step - 1) * 6);
      const float inv_t = 1.0f / temp;
      const int tk = top_k[seq];
      const float tp = top_p[seq];
      const float mp = min_p[seq];
      const uint64_t draft_key64 = static_cast<uint64_t>(seed[seq]) ^ 0xD5A7F1092B3C4E5DULL;
      const uint2 draft_key = make_uint2(
          static_cast<uint32_t>(draft_key64),
          static_cast<uint32_t>(draft_key64 >> 32));
      const uint32_t seq_len_u = static_cast<uint32_t>(lengths[seq]);

      float child_lp[6];
      long long child_tok[6];
      int child_cidx[6];
      int child_src_w[6];
      int n_children = 0;

      for (int w = 0; w < w_cur; ++w) {
        const int qslot = (step == 0) ? 0 : (1 + (step - 1) * 2 + w);
        const int q_off = (seq * 13 + qslot) * 16;
        const float p_cum = beam_cum_logp[seq * 2 + w];
        const int p_cidx = beam_cand_idx[seq * 2 + w];
        const bool parent_valid = (p_cum > -1e29f);
        const float lse = s_beam_lse[w];

        // Build temperature/top_k/top_p/min_p normalized Top-16 distribution q_top16 in FP32.
        float q_arr[16];
        int q_ids_loc[16];
        float vmax = -__builtin_inff();
        for (int k = 0; k < 16; ++k) {
          q_ids_loc[k] = s_top16_i[w][k];
          if (q_ids_loc[k] >= 0) {
            float sv = s_top16_v[w][k] * inv_t;
            if (sv > vmax) vmax = sv;
          }
        }

        float wsum = 0.0f;
        for (int k = 0; k < 16; ++k) {
          if (q_ids_loc[k] >= 0) {
            float e = __expf(s_top16_v[w][k] * inv_t - vmax);
            q_arr[k] = e;
            wsum += e;
          } else {
            q_arr[k] = 0.0f;
          }
        }
        if (wsum > 0.0f) {
          const float inv_s = 1.0f / wsum;
          for (int k = 0; k < 16; ++k) q_arr[k] *= inv_s;
        } else {
          q_arr[0] = 1.0f;
          if (q_ids_loc[0] < 0) q_ids_loc[0] = 0;
          for (int k = 1; k < 16; ++k) { q_arr[k] = 0.0f; q_ids_loc[k] = -1; }
        }

        // top_k truncation (when 1 <= tk < 16)
        if (tk >= 1 && tk < 16) {
          float s = 0.0f;
          for (int k = 0; k < tk; ++k) s += q_arr[k];
          for (int k = tk; k < 16; ++k) q_arr[k] = 0.0f;
          if (s > 0.0f) {
            const float inv_s = 1.0f / s;
            for (int k = 0; k < tk; ++k) q_arr[k] *= inv_s;
          }
        }

        // top_p truncation (always keep rank 0)
        if (tp > 0.0f && tp < 1.0f) {
          float cum = 0.0f;
          float s = 0.0f;
          bool keep = true;
          for (int k = 0; k < 16; ++k) {
            if (k == 0 || keep) {
              cum += q_arr[k];
              s += q_arr[k];
              if (cum >= tp) keep = false;
            } else {
              q_arr[k] = 0.0f;
            }
          }
          if (s > 0.0f) {
            const float inv_s = 1.0f / s;
            for (int k = 0; k < 16; ++k) q_arr[k] *= inv_s;
          }
        }

        // min_p truncation (always keep rank 0)
        if (mp > 0.0f) {
          const float thresh = q_arr[0] * mp;
          float s = 0.0f;
          for (int k = 0; k < 16; ++k) {
            if (k == 0 || q_arr[k] >= thresh) {
              s += q_arr[k];
            } else {
              q_arr[k] = 0.0f;
            }
          }
          if (s > 0.0f) {
            const float inv_s = 1.0f / s;
            for (int k = 0; k < 16; ++k) q_arr[k] *= inv_s;
          }
        }

        // Renormalize in FP64 -> exact FP32 stored in beam_q_*; draft & verify read identical FP32.
        double fsum = 0.0;
        for (int k = 0; k < 16; ++k) {
          if (!(q_ids_loc[k] >= 0 && q_arr[k] > 0.0f)) q_arr[k] = 0.0f;
          fsum += static_cast<double>(q_arr[k]);
        }
        double q_work[16];
        double rem = 0.0;
        if (fsum > 0.0) {
          const double inv_fsum = 1.0 / fsum;
          for (int k = 0; k < 16; ++k) {
            float stored = (q_arr[k] > 0.0f) ? static_cast<float>(static_cast<double>(q_arr[k]) * inv_fsum) : 0.0f;
            int sid = (stored > 0.0f) ? q_ids_loc[k] : -1;
            beam_q_ids[q_off + k] = sid;
            beam_q_probs[q_off + k] = stored;
            q_work[k] = static_cast<double>(stored);
            rem += q_work[k];
          }
        } else {
          beam_q_ids[q_off + 0] = (q_ids_loc[0] >= 0) ? q_ids_loc[0] : 0;
          beam_q_probs[q_off + 0] = 1.0f;
          q_work[0] = 1.0;
          rem = 1.0;
          for (int k = 1; k < 16; ++k) {
            beam_q_ids[q_off + k] = -1;
            beam_q_probs[q_off + k] = 0.0f;
            q_work[k] = 0.0;
          }
        }

        const uint4 r4 = mk_philox4x32_10(
            make_uint4(seq_len_u, static_cast<uint32_t>((step << 4) | w), static_cast<uint32_t>(seq), 0x13579BDFu),
            draft_key);
        const uint32_t r_u32[3] = {r4.x, r4.y, r4.z};

        for (int r = 0; r < 3; ++r) {
          const int cslot = step_off + w * 3 + r;
          int chosen_tok = 0;
          float lp = -1e30f;

          if (parent_valid && rem > 1e-12 && (!chain_only || r == 0)) {
            const double u = mk_u32_to_u01(r_u32[r]) * rem;
            double cdf = 0.0;
            int chosen_k = -1;
            int last_k = -1;
            for (int k = 0; k < 16; ++k) {
              if (q_work[k] > 0.0) {
                last_k = k;
                cdf += q_work[k];
                if (chosen_k < 0 && cdf >= u) {
                  chosen_k = k;
                }
              }
            }
            if (chosen_k < 0) chosen_k = last_k;
            if (chosen_k >= 0 && beam_q_ids[q_off + chosen_k] >= 0) {
              chosen_tok = beam_q_ids[q_off + chosen_k];
              rem -= q_work[chosen_k];
              q_work[chosen_k] = 0.0;

              // Unscaled T=1.0 calibrated log-probability of rank r (s_top16_v[w][r] - lse):
              // - Smoothly recovers exact EAGLE-2 M=8 greedy dynamic tree as T -> 0+
              // - Monotonic in sibling rank r (r=0 >= r=1 >= r=2) regardless of sampling luck
              // - Balances depth vs width using true epistemic drafter uncertainty!
              const float cal_lp = (s_top16_i[w][r] >= 0) ? (s_top16_v[w][r] - lse) : -20.0f;
              lp = p_cum + cal_lp;
              if (isnan(lp) || lp < -1e29f) lp = -1e29f;
            }
          }

          cand_tok[cand_base + cslot] = static_cast<long long>(chosen_tok);
          cand_parent[cand_base + cslot] = p_cidx;
          cand_depth[cand_base + cslot] = step + 1;
          cand_logp[cand_base + cslot] = lp;
          cand_sib_rank[cand_base + cslot] = r;
          cand_child_qslot[cand_base + cslot] = -1;

          child_lp[n_children] = lp;
          child_tok[n_children] = static_cast<long long>(chosen_tok);
          child_cidx[n_children] = cslot;
          child_src_w[n_children] = w;
          ++n_children;
        }
      }

      int best0 = 0, best1 = 1;
      if (child_lp[1] > child_lp[0]) { best0 = 1; best1 = 0; }
      for (int i = 2; i < n_children; ++i) {
        if (child_lp[i] > child_lp[best0]) {
          best1 = best0;
          best0 = i;
        } else if (child_lp[i] > child_lp[best1]) {
          best1 = i;
        }
      }
      const int pick_idx[2] = {best0, best1};
      for (int nw = 0; nw < 2; ++nw) {
        const int ci = pick_idx[nw];
        beam_prev[seq * 2 + nw] = child_tok[ci];
        beam_cum_logp[seq * 2 + nw] = child_lp[ci];
        beam_cand_idx[seq * 2 + nw] = child_cidx[ci];
        if (step < 6) {
          cand_child_qslot[cand_base + child_cidx[ci]] = 1 + step * 2 + nw;
        }
        s_chosen_src_w[nw] = child_src_w[ci];
      }
    }
    __syncthreads();
  }

  // Gather winning beam states into beam_state[seq, 0..1, tid]
  if (step < 6) {
    beam_state[(static_cast<long long>(seq) * 2 + 0) * 256 + tid] =
        beam_state_next[(static_cast<long long>(seq) * 2 + s_chosen_src_w[0]) * 256 + tid];
    beam_state[(static_cast<long long>(seq) * 2 + 1) * 256 + tid] =
        beam_state_next[(static_cast<long long>(seq) * 2 + s_chosen_src_w[1]) * 256 + tid];
  }
}

// 5b. Build M=8 prefix-closed topological tree with sibling-prefix invariant & copy q_top16 per slot.
// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ __launch_bounds__(32) void kern_markov_build_tree_m8_rej(
    const long long* __restrict__ anchor,          // [seqs]
    const long long* __restrict__ positions,       // [tokens]
    const long long* __restrict__ cand_tok,        // [seqs, 40]
    const int* __restrict__ cand_parent,           // [seqs, 40]
    const int* __restrict__ cand_depth,            // [seqs, 40]
    const float* __restrict__ cand_logp,           // [seqs, 40]
    const int* __restrict__ cand_sib_rank,         // [seqs, 40]
    const int* __restrict__ cand_child_qslot,      // [seqs, 40]
    const int* __restrict__ beam_q_ids,            // [seqs, 13, 16]
    const float* __restrict__ beam_q_probs,        // [seqs, 13, 16]
    long long* __restrict__ verify_ids,            // [tokens]
    int* __restrict__ tree_parent,                 // [seqs, 8]
    int* __restrict__ tree_depth,                  // [seqs, 8]
    unsigned long long* __restrict__ tree_mask,    // [seqs]
    long long* __restrict__ tree_pos,              // [tokens]
    int* __restrict__ tree_q_ids,                  // [seqs, 8, 16]
    float* __restrict__ tree_q_probs) {            // [seqs, 8, 16]
  if (threadIdx.x != 0) return;
  const int seq = blockIdx.x;
  const int cbase = seq * 40;
  const int base = seq << 3;
  constexpr int kNumCands = 39;

  bool picked[40];
  for (int i = 0; i < kNumCands; ++i) picked[i] = false;

  int sel[7];
  // Greedy frontier selection:
  // 1) parent must be picked (connected prefix-closed tree)
  // 2) sibling-prefix invariant: cand_sib_rank > 0 requires previous sibling picked
  //    (guarantees children of every node are an exact prefix {x_1, ..., x_m} of without-replacement draws!)
  for (int k = 0; k < 7; ++k) {
    int best_i = -1;
    float best_lp = -1e35f;
    int best_dep = 99;
    for (int i = 0; i < kNumCands; ++i) {
      if (picked[i]) continue;
      const int p = cand_parent[cbase + i];
      if (p >= 0 && !picked[p]) continue;
      const int sr = cand_sib_rank[cbase + i];
      if (sr > 0 && !picked[i - 1]) continue;
      float lp = cand_logp[cbase + i];
      if (isnan(lp)) lp = -1e30f;
      if (lp <= -1e29f && best_i >= 0) continue;
      const int dep = cand_depth[cbase + i];
      if (best_i < 0 || lp > best_lp || (lp == best_lp && dep < best_dep)) {
        best_i = i;
        best_lp = lp;
        best_dep = dep;
      }
    }
    picked[best_i] = true;
    sel[k] = best_i;
  }

  // Insertion sort sel[0..6] by (depth asc, logp desc, sib_rank asc)
  // Guarantees: (1) parent < child (topological), (2) sib_0 < sib_1 < sib_2 for every parent.
  for (int i = 1; i < 7; ++i) {
    int key = sel[i];
    int kd = cand_depth[cbase + key];
    float klp = cand_logp[cbase + key];
    int ksr = cand_sib_rank[cbase + key];
    int j = i - 1;
    while (j >= 0) {
      int jd = cand_depth[cbase + sel[j]];
      float jlp = cand_logp[cbase + sel[j]];
      int jsr = cand_sib_rank[cbase + sel[j]];
      if (jd > kd || (jd == kd && (jlp < klp || (jlp == klp && jsr > ksr)))) {
        sel[j + 1] = sel[j];
        --j;
      } else {
        break;
      }
    }
    sel[j + 1] = key;
  }

  int cand_to_slot[40];
  for (int i = 0; i < kNumCands; ++i) cand_to_slot[i] = -1;
  for (int s = 0; s < 7; ++s) cand_to_slot[sel[s]] = s + 1;

  const long long anchor_pos = positions[base];
  verify_ids[base + 0] = anchor[seq];
  tree_parent[base + 0] = -1;
  tree_depth[base + 0] = 0;
  tree_pos[base + 0] = anchor_pos;

  // Copy root's Top-16 q distribution (beam qslot 0) into tree_q_*[seq, 0, :]
  {
    const int src_off = (seq * 13 + 0) * 16;
    const int dst_off = (seq * 8 + 0) * 16;
    for (int k = 0; k < 16; ++k) {
      tree_q_ids[dst_off + k] = beam_q_ids[src_off + k];
      tree_q_probs[dst_off + k] = beam_q_probs[src_off + k];
    }
  }

  int local_parent[8];
  local_parent[0] = -1;
  for (int s = 0; s < 7; ++s) {
    const int ci = sel[s];
    const int p_ci = cand_parent[cbase + ci];
    const int p_slot = (p_ci < 0) ? 0 : cand_to_slot[p_ci];
    const int dep = cand_depth[cbase + ci];
    verify_ids[base + s + 1] = cand_tok[cbase + ci];
    tree_parent[base + s + 1] = p_slot;
    tree_depth[base + s + 1] = dep;
    tree_pos[base + s + 1] = anchor_pos + static_cast<long long>(dep);
    local_parent[s + 1] = p_slot;

    const int qs = cand_child_qslot[cbase + ci];
    const int dst_off = (seq * 8 + (s + 1)) * 16;
    if (qs >= 0) {
      const int src_off = (seq * 13 + qs) * 16;
      for (int k = 0; k < 16; ++k) {
        tree_q_ids[dst_off + k] = beam_q_ids[src_off + k];
        tree_q_probs[dst_off + k] = beam_q_probs[src_off + k];
      }
    } else {
      for (int k = 0; k < 16; ++k) {
        tree_q_ids[dst_off + k] = -1;
        tree_q_probs[dst_off + k] = 0.0f;
      }
    }
  }

  unsigned long long mask = 0ULL;
  for (int row = 0; row < 8; ++row) {
    int cur = row;
    while (cur >= 0) {
      mask |= (1ULL << (row * 8 + cur));
      cur = local_parent[cur];
    }
  }
  tree_mask[seq] = mask;
}
