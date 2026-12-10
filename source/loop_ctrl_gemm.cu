// SPDX-License-Identifier: Apache-2.0
// Low-M (T <= 16) batched split-K PDL BF16 MMA kernels for Inkling-2-Mini rank-64
// gated loop controllers (`pre_attn_mix_cross_ctrl_{swa,full}` 3x & `pre_mlp_*_mix_ctrl` 1x).
//
// Replaces 6x (pre_attn) / 2x (pre_mlp) sequential non-PDL cuBLAS calls on tiny
// [64, 4608] and [4608, 64] matrices with two 1-wave PDL kernels:
//   - s2: [T, 4608] @ [64, 4608]^T -> h_part[S, SPLIT_K, T, 64] (f32)
//         Prefetches 100% of w_down BEFORE griddepcontrol.wait (zero DRAM bubble).
//   - s3: reduces h_part -> bf16 in SMEM (matching cublaslt_bf16_tn rounding),
//         then [T, 64] @ [4608, 64]^T -> fg[T, 4608] (f32) in 1 single MMA K-step.
//         Prefetches 100% of w_fg BEFORE griddepcontrol.wait (zero K-loop).

#include <cuda_bf16.h>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kCtrlK = 4608;   // 2 * H (H = 2304)
constexpr int kCtrlRank = 64;  // rank-64 bottleneck

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_w_v8(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ u32x8 ld_x_v8(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.L1::evict_last.L2::evict_last.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void mma_m16n8k16_acc(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_v8_step(
    float (&acc)[4], const u32x8& x0, const u32x8& x1, const u32x8& w) {
  mma_m16n8k16_acc(acc, x0.v[0], x1.v[0], x0.v[1], x1.v[1], w.v[0], w.v[1]);
  mma_m16n8k16_acc(acc, x0.v[2], x1.v[2], x0.v[3], x1.v[3], w.v[2], w.v[3]);
  mma_m16n8k16_acc(acc, x0.v[4], x1.v[4], x0.v[5], x1.v[5], w.v[4], w.v[5]);
  mma_m16n8k16_acc(acc, x0.v[6], x1.v[6], x0.v[7], x1.v[7], w.v[6], w.v[7]);
}

template <int SPLIT_K, bool M_LE_8>
__device__ __forceinline__ void run_ctrl_s2_splitk(
    const bf16* __restrict__ cat_s,
    const bf16* __restrict__ wd_s,
    float* __restrict__ h_part,
    int s,
    int T) {
  if (T <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  constexpr int kWarps = 4;
  constexpr int kStep = kWarps * 64;
  constexpr int kChunk = kCtrlK / SPLIT_K;
  constexpr int kIters = kChunk / kStep;
  static_assert(kChunk * SPLIT_K == kCtrlK);
  static_assert(kIters * kStep == kChunk);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n_base = blockIdx.x * 8;
  const int ks = blockIdx.y;
  const int n_row = n_base + g;
  const int k_base = ks * kChunk + warp * 64;

  const bf16* w_ptr = wd_s + static_cast<int64_t>(n_row) * kCtrlK + k_base + t * 16;
  u32x8 wv[kIters];
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    wv[it] = ld_w_v8(w_ptr + it * kStep);
  }

  pdl_wait();

  const bf16* x0_ptr = cat_s + static_cast<int64_t>(g) * kCtrlK + k_base + t * 16;
  const bf16* x1_ptr = cat_s + static_cast<int64_t>(g + 8) * kCtrlK + k_base + t * 16;
  const bool x0_ok = (g < T);
  const bool x1_ok = (!M_LE_8) && (g + 8 < T);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    u32x8 x0 = x0_ok ? ld_x_v8(x0_ptr + it * kStep) : u32x8{};
    u32x8 x1 = x1_ok ? ld_x_v8(x1_ptr + it * kStep) : u32x8{};
    mma_v8_step(acc, x0, x1, wv[it]);
  }

  __shared__ float4 s_red[kWarps - 1][32];
  if (warp > 0) {
    s_red[warp - 1][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
  __syncthreads();

  pdl_launch_dependents();

  if (warp == 0) {
#pragma unroll
    for (int w = 0; w < kWarps - 1; ++w) {
      float4 v = s_red[w][lane];
      acc[0] += v.x;
      acc[1] += v.y;
      acc[2] += v.z;
      acc[3] += v.w;
    }
    const int col0 = n_base + 2 * t;
    float* dst = h_part + static_cast<int64_t>(s * SPLIT_K + ks) * (T * kCtrlRank);
    if (x0_ok) {
      *reinterpret_cast<float2*>(dst + g * kCtrlRank + col0) = make_float2(acc[0], acc[1]);
    }
    if (x1_ok) {
      *reinterpret_cast<float2*>(dst + (g + 8) * kCtrlRank + col0) = make_float2(acc[2], acc[3]);
    }
  }
}

template <int SPLIT_K, int WARPS, bool M_LE_8>
__device__ __forceinline__ void run_ctrl_s3_reduce(
    const float* __restrict__ h_part,
    const bf16* __restrict__ wfg_s,
    float* __restrict__ fg_s,
    int s,
    int T) {
  if (T <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  constexpr int kThreads = WARPS * 32;
  constexpr int kRowsPerCta = WARPS * 8;
  constexpr int kSmemPitch = 72;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n_base = blockIdx.x * kRowsPerCta + warp * 8;
  const int n_row = n_base + g;

  u32x8 wv = ld_w_v8(wfg_s + static_cast<int64_t>(n_row) * kCtrlRank + t * 16);

  pdl_wait();
  pdl_launch_dependents();

  __shared__ alignas(16) bf16 s_h[M_LE_8 ? 8 : 16][kSmemPitch];
  const int total_vec4 = T * (kCtrlRank / 4);
  const float4* hp_v4 = reinterpret_cast<const float4*>(
      h_part + static_cast<int64_t>(s * SPLIT_K) * (T * kCtrlRank));

  for (int vidx = tid; vidx < total_vec4; vidx += kThreads) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < SPLIT_K; ++ks) {
      const float4 v = hp_v4[ks * total_vec4 + vidx];
      s0 += v.x;
      s1 += v.y;
      s2 += v.z;
      s3 += v.w;
    }
    const int row = vidx >> 4;
    const int col = (vidx & 15) << 2;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
    *reinterpret_cast<uint2*>(&s_h[row][col]) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b01),
        *reinterpret_cast<const uint32_t*>(&b23));
  }
  __syncthreads();

  auto load_smem_v8 = [&](int row) -> u32x8 {
    u32x8 r;
    const uint4 lo = *reinterpret_cast<const uint4*>(&s_h[row][t * 16]);
    const uint4 hi = *reinterpret_cast<const uint4*>(&s_h[row][t * 16 + 8]);
    r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
    r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
    return r;
  };

  const bool x0_ok = (g < T);
  const bool x1_ok = (!M_LE_8) && (g + 8 < T);
  u32x8 x0 = x0_ok ? load_smem_v8(g) : u32x8{};
  u32x8 x1 = x1_ok ? load_smem_v8(g + 8) : u32x8{};

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_v8_step(acc, x0, x1, wv);

  const int col0 = n_base + 2 * t;
  if (x0_ok) {
    *reinterpret_cast<float2*>(fg_s + static_cast<int64_t>(g) * kCtrlK + col0) = make_float2(acc[0], acc[1]);
  }
  if (x1_ok) {
    *reinterpret_cast<float2*>(fg_s + static_cast<int64_t>(g + 8) * kCtrlK + col0) = make_float2(acc[2], acc[3]);
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(128, 4) void kern_ctrl_s2_3x_m8(
    const bf16* __restrict__ cat0,
    const bf16* __restrict__ cat1,
    const bf16* __restrict__ cat2,
    const bf16* __restrict__ wd0,
    const bf16* __restrict__ wd1,
    const bf16* __restrict__ wd2,
    float* __restrict__ h_part,
    int T) {
  const int s = blockIdx.z;
  const bf16* cat_s = (s == 0) ? cat0 : ((s == 1) ? cat1 : cat2);
  const bf16* wd_s = (s == 0) ? wd0 : ((s == 1) ? wd1 : wd2);
  run_ctrl_s2_splitk<6, true>(cat_s, wd_s, h_part, s, T);
}

extern "C" __global__ __launch_bounds__(128, 4) void kern_ctrl_s2_3x_m16(
    const bf16* __restrict__ cat0,
    const bf16* __restrict__ cat1,
    const bf16* __restrict__ cat2,
    const bf16* __restrict__ wd0,
    const bf16* __restrict__ wd1,
    const bf16* __restrict__ wd2,
    float* __restrict__ h_part,
    int T) {
  const int s = blockIdx.z;
  const bf16* cat_s = (s == 0) ? cat0 : ((s == 1) ? cat1 : cat2);
  const bf16* wd_s = (s == 0) ? wd0 : ((s == 1) ? wd1 : wd2);
  run_ctrl_s2_splitk<6, false>(cat_s, wd_s, h_part, s, T);
}

extern "C" __global__ __launch_bounds__(384, 2) void kern_ctrl_s3_3x_m8(
    const float* __restrict__ h_part,
    const bf16* __restrict__ wfg0,
    const bf16* __restrict__ wfg1,
    const bf16* __restrict__ wfg2,
    float* __restrict__ fg0,
    float* __restrict__ fg1,
    float* __restrict__ fg2,
    int T) {
  const int s = blockIdx.y;
  const bf16* wfg_s = (s == 0) ? wfg0 : ((s == 1) ? wfg1 : wfg2);
  float* fg_s = (s == 0) ? fg0 : ((s == 1) ? fg1 : fg2);
  run_ctrl_s3_reduce<6, 12, true>(h_part, wfg_s, fg_s, s, T);
}

extern "C" __global__ __launch_bounds__(384, 2) void kern_ctrl_s3_3x_m16(
    const float* __restrict__ h_part,
    const bf16* __restrict__ wfg0,
    const bf16* __restrict__ wfg1,
    const bf16* __restrict__ wfg2,
    float* __restrict__ fg0,
    float* __restrict__ fg1,
    float* __restrict__ fg2,
    int T) {
  const int s = blockIdx.y;
  const bf16* wfg_s = (s == 0) ? wfg0 : ((s == 1) ? wfg1 : wfg2);
  float* fg_s = (s == 0) ? fg0 : ((s == 1) ? fg1 : fg2);
  run_ctrl_s3_reduce<6, 12, false>(h_part, wfg_s, fg_s, s, T);
}

extern "C" __global__ __launch_bounds__(128, 4) void kern_ctrl_s2_1x_m8(
    const bf16* __restrict__ cat,
    const bf16* __restrict__ wd,
    float* __restrict__ h_part,
    int T) {
  run_ctrl_s2_splitk<18, true>(cat, wd, h_part, 0, T);
}

extern "C" __global__ __launch_bounds__(128, 4) void kern_ctrl_s2_1x_m16(
    const bf16* __restrict__ cat,
    const bf16* __restrict__ wd,
    float* __restrict__ h_part,
    int T) {
  run_ctrl_s2_splitk<18, false>(cat, wd, h_part, 0, T);
}

extern "C" __global__ __launch_bounds__(128, 4) void kern_ctrl_s3_1x_m8(
    const float* __restrict__ h_part,
    const bf16* __restrict__ wfg,
    float* __restrict__ fg,
    int T) {
  run_ctrl_s3_reduce<18, 4, true>(h_part, wfg, fg, 0, T);
}

extern "C" __global__ __launch_bounds__(128, 4) void kern_ctrl_s3_1x_m16(
    const float* __restrict__ h_part,
    const bf16* __restrict__ wfg,
    float* __restrict__ fg,
    int T) {
  run_ctrl_s3_reduce<18, 4, false>(h_part, wfg, fg, 0, T);
}
