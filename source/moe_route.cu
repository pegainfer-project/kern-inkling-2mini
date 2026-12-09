// SPDX-License-Identifier: Apache-2.0
// SM120 MoE routing kernels for Inkling-2-Mini (E=128, TOPK=8, route_scale=8.0):
//   - moe_router_topk: sigmoid(logits) + bias -> deterministic top-8 -> log-sigmoid softmax * 8.0
//   - moe_route_metadata_small: single-CTA counting sort for T <= 1024 (SMEM <= 66.5 KiB)
//   - moe_route_count / moe_route_scan / moe_route_scatter: multi-CTA counting sort for arbitrary T

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr float kRouteScale = 8.0f;
constexpr int kRouterH = 2304;
constexpr int kRouterSplitK = 9;  // 2304 = 9 * 256 (1 single v8 load/thread, 144 CTAs)

struct alignas(32) u32x8_r {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8_r ld_rw_v8(const void* ptr) {
  u32x8_r r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ u32x8_r ld_rx_v8(const void* ptr) {
  u32x8_r r;
  asm volatile(
      "ld.global.L1::evict_last.L2::evict_last.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ void mma_r_m16n8k16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool M_LE_8>
__device__ __forceinline__ void run_router_gemm_splitk(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits_part,
    int T) {
  if (T <= 0) {
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    return;
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n_base = blockIdx.x * 8;
  const int ks = blockIdx.y;
  const int n_row = n_base + g;
  const int k_base = ks * 256 + warp * 64 + t * 16;

  // Prefetch 100% of gate_weight BEFORE pdl_wait (zero K-loop!).
  u32x8_r wv = ld_rw_v8(w + static_cast<int64_t>(n_row) * kRouterH + k_base);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const bool x0_ok = (g < T);
  const bool x1_ok = (!M_LE_8) && (g + 8 < T);
  u32x8_r x0 = x0_ok ? ld_rx_v8(x + static_cast<int64_t>(g) * kRouterH + k_base) : u32x8_r{};
  u32x8_r x1 = x1_ok ? ld_rx_v8(x + static_cast<int64_t>(g + 8) * kRouterH + k_base) : u32x8_r{};

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma_r_m16n8k16(acc, x0.v[0], x1.v[0], x0.v[1], x1.v[1], wv.v[0], wv.v[1]);
  mma_r_m16n8k16(acc, x0.v[2], x1.v[2], x0.v[3], x1.v[3], wv.v[2], wv.v[3]);
  mma_r_m16n8k16(acc, x0.v[4], x1.v[4], x0.v[5], x1.v[5], wv.v[4], wv.v[5]);
  mma_r_m16n8k16(acc, x0.v[6], x1.v[6], x0.v[7], x1.v[7], wv.v[6], wv.v[7]);

  __shared__ float4 s_red[3][32];
  if (warp > 0) {
    s_red[warp - 1][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
  __syncthreads();

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  if (warp == 0) {
#pragma unroll
    for (int ww = 0; ww < 3; ++ww) {
      float4 v = s_red[ww][lane];
      acc[0] += v.x;
      acc[1] += v.y;
      acc[2] += v.z;
      acc[3] += v.w;
    }
    const int col0 = n_base + 2 * t;
    float* dst = logits_part + static_cast<int64_t>(ks) * (T * kNumExperts);
    if (x0_ok) {
      *reinterpret_cast<float2*>(dst + g * kNumExperts + col0) = make_float2(acc[0], acc[1]);
    }
    if (x1_ok) {
      *reinterpret_cast<float2*>(dst + (g + 8) * kNumExperts + col0) = make_float2(acc[2], acc[3]);
    }
  }
}

__device__ __forceinline__ uint32_t ord_f32(float f) {
  uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ unsigned same_lanes(int expert) {
  unsigned same = 0xFFFFFFFFu;
#pragma unroll
  for (int bit = 0; bit < 7; ++bit) {
    bool set = (expert >> bit) & 1;
    unsigned lanes = __ballot_sync(0xFFFFFFFFu, set);
    same &= set ? lanes : ~lanes;
  }
  // Distinguish out-of-range sentinel (>= 128) from valid experts (0..127)
  bool oob = (expert >= kNumExperts);
  unsigned oob_lanes = __ballot_sync(0xFFFFFFFFu, oob);
  same &= oob ? oob_lanes : ~oob_lanes;
  return same;
}

__device__ __forceinline__ int block_exclusive_scan_128(int* values, int* warp_sums) {
  constexpr int kWarps = 32;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int v = (threadIdx.x < kNumExperts) ? values[threadIdx.x] : 0;
  int x = v;
#pragma unroll
  for (int s = 1; s < 32; s *= 2) {
    int y = __shfl_up_sync(0xFFFFFFFFu, x, s);
    if (lane >= s) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = warp_sums[lane];
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
      int y = __shfl_up_sync(0xFFFFFFFFu, w, s);
      if (lane >= s) w += y;
    }
    warp_sums[lane] = w;
  }
  __syncthreads();
  int total = warp_sums[kWarps - 1];
  if (threadIdx.x < kNumExperts) {
    values[threadIdx.x] = x - v + (warp ? warp_sums[warp - 1] : 0);
  }
  __syncthreads();
  return total;
}

}  // namespace

// Grid: (ceil_div(T, 8), 1, 1), Block: (256, 1, 1) — 1 warp (32 lanes x 4 experts = 128) per token.
extern "C" __global__ void __launch_bounds__(256) moe_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int T) {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int t = blockIdx.x * 8 + warp;

  if (t < T) {
    const float4 lv = *reinterpret_cast<const float4*>(logits + int64_t(t) * kNumExperts + lane * 4);
    const float4 bv = *reinterpret_cast<const float4*>(bias + lane * 4);
    const float l4[4] = {lv.x, lv.y, lv.z, lv.w};
    const float b4[4] = {bv.x, bv.y, bv.z, bv.w};

    uint64_t keys[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int e = lane * 4 + j;
      float sig = __fdiv_rn(1.0f, 1.0f + expf(-l4[j]));
      float sel = sig + b4[j];
      keys[j] = (uint64_t(ord_f32(sel)) << 16) | uint64_t(kNumExperts - e);
    }

    int pick_e = 0;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      uint64_t m = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
#pragma unroll
      for (int s = 16; s >= 1; s >>= 1) {
        uint64_t peer = __shfl_xor_sync(0xFFFFFFFFu, m, s);
        if (peer > m) m = peer;
      }
      int my_e = -1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (keys[j] == m) {
          my_e = lane * 4 + j;
          keys[j] = 0ULL;
        }
      }
      int winner_lane = __ffs(__ballot_sync(0xFFFFFFFFu, my_e >= 0)) - 1;
      int chosen_e = __shfl_sync(0xFFFFFFFFu, my_e, winner_lane);
      if (lane == k) pick_e = chosen_e;
    }

    float log_p = -INFINITY;
    if (lane < kTopK) {
      float z = logits[int64_t(t) * kNumExperts + pick_e];
      log_p = fminf(z, 0.0f) - log1pf(expf(-fabsf(z)));
    }
    float max_lp = log_p;
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 1));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 4));

    float s = (lane < kTopK) ? expf(log_p - max_lp) : 0.0f;
    // Exact ((s0 + s2) + (s1 + s3)) + ((s4 + s6) + (s5 + s7)) summation order
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    float total = __shfl_sync(0xFFFFFFFFu, s, 0);

    if (lane < kTopK) {
      float logsumexp = max_lp + logf(total);
      float w = expf(log_p - logsumexp) * kRouteScale;
      ids[int64_t(t) * kTopK + lane] = pick_e;
      weights[int64_t(t) * kTopK + lane] = w;
    }
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Single-CTA stable counting sort for n = T * 8 <= 8192 (T <= 1024).
// Dynamic SMEM required: ((n + 31) / 32) * 256 + 1024 bytes (<= 66560 B <= 101376 B on SM120).
// Grid: (1, 1, 1), Block: (1024, 1, 1)
extern "C" __global__ void __launch_bounds__(1024) moe_route_metadata_small(
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int n) {
  constexpr int kThreads = 1024;
  constexpr int kWarps = 32;
  constexpr int kMaxRounds = 8;

  extern __shared__ __align__(16) unsigned char smem[];
  int const chunks = (n + 31) / 32;
  uint16_t* chunk_counts = reinterpret_cast<uint16_t*>(smem);
  int* expert_start = reinterpret_cast<int*>(smem + size_t(chunks) * kNumExperts * sizeof(uint16_t));
  __shared__ int warp_sums[kWarps];

  int const lane = threadIdx.x & 31;
  int const warp = threadIdx.x >> 5;

  for (int i = threadIdx.x; i < chunks * (kNumExperts / 8); i += kThreads) {
    reinterpret_cast<uint4*>(chunk_counts)[i] = make_uint4(0, 0, 0, 0);
  }
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int expert[kMaxRounds], rank[kMaxRounds];
  float weight[kMaxRounds];
#pragma unroll
  for (int r = 0; r < kMaxRounds; ++r) {
    int p = r * kThreads + threadIdx.x;
    expert[r] = (p < n) ? ids[p] : kNumExperts;
    weight[r] = (p < n) ? weights[p] : 0.0f;
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < kMaxRounds; ++r) {
    if (r * kThreads + warp * 32 >= n) break;
    unsigned same = same_lanes(expert[r]);
    rank[r] = __popc(same & ((1u << lane) - 1));
    if (expert[r] < kNumExperts && lane == __ffs(same) - 1) {
      chunk_counts[(r * kWarps + warp) * kNumExperts + expert[r]] = uint16_t(__popc(same));
    }
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int e = threadIdx.x;
    int sum = 0;
    for (int c = 0; c < chunks; ++c) {
      int cnt = chunk_counts[c * kNumExperts + e];
      chunk_counts[c * kNumExperts + e] = uint16_t(sum);
      sum += cnt;
    }
    expert_start[e] = sum;
  }
  __syncthreads();

  int total = block_exclusive_scan_128(expert_start, warp_sums);
  if (threadIdx.x == 0) expert_start[kNumExperts] = total;
  __syncthreads();

  if (threadIdx.x <= kNumExperts) {
    m_indptr[threadIdx.x] = expert_start[threadIdx.x];
  }
  if (threadIdx.x < kNumExperts) {
    counts[threadIdx.x] = expert_start[threadIdx.x + 1] - expert_start[threadIdx.x];
  }

#pragma unroll
  for (int r = 0; r < kMaxRounds; ++r) {
    int p = r * kThreads + threadIdx.x;
    if (p < n) {
      int e = expert[r];
      int dst = expert_start[e] + chunk_counts[(p >> 5) * kNumExperts + e] + rank[r];
      sorted_ids[dst] = e;
      dst2src[dst] = p;
      gammas[dst] = weight[r];
      src2dst[p] = dst;
    }
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Multi-CTA fallback Stage 1: per-block histogram over 256-id chunks.
// Grid: (ceil_div(n, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) moe_route_count(
    const int* __restrict__ ids,
    int* __restrict__ block_counts,
    int n) {
  __shared__ int cnt[kNumExperts];
  if (threadIdx.x < kNumExperts) cnt[threadIdx.x] = 0;
  __syncthreads();
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int p = blockIdx.x * 256 + threadIdx.x;
  if (p < n) {
    int e = ids[p];
    if (e >= 0 && e < kNumExperts) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < kNumExperts) {
    block_counts[blockIdx.x * kNumExperts + threadIdx.x] = cnt[threadIdx.x];
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Multi-CTA fallback Stage 2: scan per-block counts into m_indptr, counts, and block_offsets.
// Grid: (1, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) moe_route_scan(
    const int* __restrict__ block_counts,
    int* __restrict__ block_offsets,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int n) {
  int const num_blocks = (n + 255) / 256;
  __shared__ int expert_start[kNumExperts + 1];
  __shared__ int warp_sums[4];
  int e = threadIdx.x;
  int lane = e & 31;
  int warp = e >> 5;

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int run = 0;
  for (int b = 0; b < num_blocks; ++b) {
    int c = block_counts[b * kNumExperts + e];
    block_offsets[b * kNumExperts + e] = run;
    run += c;
  }
  counts[e] = run;

  int x = run;
#pragma unroll
  for (int s = 1; s < 32; s *= 2) {
    int y = __shfl_up_sync(0xFFFFFFFFu, x, s);
    if (lane >= s) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0 && lane < 4) {
    int w = warp_sums[lane];
#pragma unroll
    for (int s = 1; s < 4; s *= 2) {
      int y = __shfl_up_sync(0xFu, w, s);
      if (lane >= s) w += y;
    }
    warp_sums[lane] = w;
  }
  __syncthreads();
  int base = x - run + (warp ? warp_sums[warp - 1] : 0);
  expert_start[e] = base;
  if (e == 0) expert_start[kNumExperts] = warp_sums[3];
  m_indptr[e] = base;
  if (e == 0) m_indptr[kNumExperts] = expert_start[kNumExperts];
  __syncthreads();

  for (int b = 0; b < num_blocks; ++b) {
    block_offsets[b * kNumExperts + e] += base;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Multi-CTA fallback Stage 3: stable scatter using per-block offsets.
// Grid: (ceil_div(n, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) moe_route_scatter(
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    const int* __restrict__ block_offsets,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int n) {
  __shared__ uint16_t warp_counts[8][kNumExperts];
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int p = blockIdx.x * 256 + threadIdx.x;

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  for (int i = threadIdx.x; i < 8 * (kNumExperts / 8); i += 256) {
    reinterpret_cast<uint4*>(&warp_counts[0][0])[i] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  int e = (p < n) ? ids[p] : kNumExperts;
  float w = (p < n) ? weights[p] : 0.0f;
  unsigned same = same_lanes(e);
  int rank = __popc(same & ((1u << lane) - 1));
  if (e < kNumExperts && lane == __ffs(same) - 1) {
    warp_counts[warp][e] = uint16_t(__popc(same));
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int sum = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      int c = warp_counts[g][threadIdx.x];
      warp_counts[g][threadIdx.x] = uint16_t(sum);
      sum += c;
    }
  }
  __syncthreads();

  if (p < n) {
    int dst = block_offsets[blockIdx.x * kNumExperts + e] + warp_counts[warp][e] + rank;
    sorted_ids[dst] = e;
    dst2src[dst] = p;
    gammas[dst] = w;
    src2dst[p] = dst;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Bit-exact fused Router TopK + Single-CTA Counting Sort for T <= 32 (reads cuBLAS logits directly).
// Eliminates global write/read roundtrip of ids & weights and merges two launches into one.
template <int kBlockThreads, int kMaxTokens, int kSplitK = 1>
__device__ __forceinline__ void moe_router_topk_meta_impl(
    const float* __restrict__ logits_in,
    float* __restrict__ logits_out,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int T) {
  constexpr int kMaxN = kMaxTokens * kTopK;
  constexpr int kMaxChunks = (kMaxN + 31) >> 5;

  __shared__ int s_ids[kMaxN];
  __shared__ float s_w[kMaxN];
  __shared__ uint16_t s_chunk_counts[kMaxChunks][kNumExperts];
  __shared__ int s_expert_start[kNumExperts + 1];
  __shared__ int s_warp_sums[4];

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const n = T * kTopK;
  int const chunks = (n + 31) >> 5;

  // Zero chunk_counts and prefetch static bias BEFORE PDL wait
  int const zero_u4 = chunks * (kNumExperts / 8);
  for (int i = threadIdx.x; i < zero_u4; i += kBlockThreads) {
    reinterpret_cast<uint4*>(&s_chunk_counts[0][0])[i] = make_uint4(0, 0, 0, 0);
  }
  const float4 bv = *reinterpret_cast<const float4*>(bias + lane * 4);
  const float b4[4] = {bv.x, bv.y, bv.z, bv.w};

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  if (warp < T) {
    int const t = warp;
    float4 lv;
    if constexpr (kSplitK == 1) {
      lv = *reinterpret_cast<const float4*>(logits_in + int64_t(t) * kNumExperts + lane * 4);
    } else {
      lv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const int stride = T * kNumExperts;
#pragma unroll
      for (int ks = 0; ks < kSplitK; ++ks) {
        float4 pv = *reinterpret_cast<const float4*>(
            logits_in + int64_t(ks) * stride + int64_t(t) * kNumExperts + lane * 4);
        lv.x += pv.x;
        lv.y += pv.y;
        lv.z += pv.z;
        lv.w += pv.w;
      }
      if (logits_out != nullptr) {
        *reinterpret_cast<float4*>(logits_out + int64_t(t) * kNumExperts + lane * 4) = lv;
      }
    }
    const float l4[4] = {lv.x, lv.y, lv.z, lv.w};

    uint64_t keys[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int e = lane * 4 + j;
      float sig = __fdiv_rn(1.0f, 1.0f + expf(-l4[j]));
      float sel = sig + b4[j];
      keys[j] = (uint64_t(ord_f32(sel)) << 16) | uint64_t(kNumExperts - e);
    }

    int pick_e = 0;
    float pick_z = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      uint64_t m = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
#pragma unroll
      for (int s = 16; s >= 1; s >>= 1) {
        uint64_t peer = __shfl_xor_sync(0xFFFFFFFFu, m, s);
        if (peer > m) m = peer;
      }
      int my_e = -1;
      float my_z = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (keys[j] == m) {
          my_e = lane * 4 + j;
          my_z = l4[j];
          keys[j] = 0ULL;
        }
      }
      int winner_lane = __ffs(__ballot_sync(0xFFFFFFFFu, my_e >= 0)) - 1;
      int chosen_e = __shfl_sync(0xFFFFFFFFu, my_e, winner_lane);
      float chosen_z = __shfl_sync(0xFFFFFFFFu, my_z, winner_lane);
      if (lane == k) {
        pick_e = chosen_e;
        pick_z = chosen_z;
      }
    }

    float log_p = -INFINITY;
    if (lane < kTopK) {
      log_p = fminf(pick_z, 0.0f) - log1pf(expf(-fabsf(pick_z)));
    }
    float max_lp = log_p;
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 1));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 4));

    float s = (lane < kTopK) ? expf(log_p - max_lp) : 0.0f;
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    float total = __shfl_sync(0xFFFFFFFFu, s, 0);

    if (lane < kTopK) {
      float logsumexp = max_lp + logf(total);
      float w = expf(log_p - logsumexp) * kRouteScale;
      int p = t * kTopK + lane;
      ids[p] = pick_e;
      weights[p] = w;
      s_ids[p] = pick_e;
      s_w[p] = w;
    }
  }
  __syncthreads();

  int const p = threadIdx.x;
  int const e = (p < n) ? s_ids[p] : kNumExperts;
  float const w = (p < n) ? s_w[p] : 0.0f;
  int rank = 0;
  if (warp < chunks) {
    unsigned same = same_lanes(e);
    rank = __popc(same & ((1u << lane) - 1));
    if (e < kNumExperts && lane == __ffs(same) - 1) {
      s_chunk_counts[warp][e] = uint16_t(__popc(same));
    }
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int ex = threadIdx.x;
    int sum = 0;
    for (int c = 0; c < chunks; ++c) {
      int cnt = s_chunk_counts[c][ex];
      s_chunk_counts[c][ex] = uint16_t(sum);
      sum += cnt;
    }
    int x = sum;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
      int y = __shfl_up_sync(0xFFFFFFFFu, x, s);
      if (lane >= s) x += y;
    }
    if (lane == 31) s_warp_sums[warp] = x;
    counts[ex] = sum;
    s_expert_start[ex] = x - sum;
  }
  __syncthreads();

  if (warp == 0 && lane < 4) {
    int ws = s_warp_sums[lane];
#pragma unroll
    for (int s = 1; s < 4; s *= 2) {
      int y = __shfl_up_sync(0xFu, ws, s);
      if (lane >= s) ws += y;
    }
    s_warp_sums[lane] = ws;
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int base = s_expert_start[threadIdx.x] + (warp ? s_warp_sums[warp - 1] : 0);
    s_expert_start[threadIdx.x] = base;
    m_indptr[threadIdx.x] = base;
    if (threadIdx.x == 0) {
      s_expert_start[kNumExperts] = s_warp_sums[3];
      m_indptr[kNumExperts] = s_warp_sums[3];
    }
  }
  __syncthreads();

  if (p < n) {
    int dst = s_expert_start[e] + s_chunk_counts[warp][e] + rank;
    sorted_ids[dst] = e;
    dst2src[dst] = p;
    gammas[dst] = w;
    src2dst[p] = dst;
  }
}

// Grid: (16, 9, 1) = 144 CTAs, Block: (128, 1, 1) — T <= 8 / 9..16 PDL BF16->FP32 router GEMM
extern "C" __global__ void __launch_bounds__(128, 4) moe_router_gemm_m8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits_part,
    int T) {
  run_router_gemm_splitk<true>(x, w, logits_part, T);
}

extern "C" __global__ void __launch_bounds__(128, 4) moe_router_gemm_m16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits_part,
    int T) {
  run_router_gemm_splitk<false>(x, w, logits_part, T);
}

// Grid: (1, 1, 1), Block: (256, 1, 1) — T <= 8 (n <= 64, 8 warps = 1 warp/token)
extern "C" __global__ void __launch_bounds__(256) moe_router_topk_meta_t8(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int T) {
  moe_router_topk_meta_impl<256, 8, 1>(
      logits, nullptr, bias, ids, weights, sorted_ids, src2dst, dst2src, gammas, counts, m_indptr, T);
}

// Grid: (1, 1, 1), Block: (512, 1, 1) — 9 <= T <= 16 (n <= 128, 16 warps = 1 warp/token)
extern "C" __global__ void __launch_bounds__(512) moe_router_topk_meta_t16(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int T) {
  moe_router_topk_meta_impl<512, 16, 1>(
      logits, nullptr, bias, ids, weights, sorted_ids, src2dst, dst2src, gammas, counts, m_indptr, T);
}

extern "C" __global__ void __launch_bounds__(256) moe_router_topk_meta_t8_splitk(
    const float* __restrict__ logits_part,
    float* __restrict__ logits_out,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int T) {
  moe_router_topk_meta_impl<256, 8, kRouterSplitK>(
      logits_part, logits_out, bias, ids, weights, sorted_ids, src2dst, dst2src, gammas, counts, m_indptr, T);
}

extern "C" __global__ void __launch_bounds__(512) moe_router_topk_meta_t16_splitk(
    const float* __restrict__ logits_part,
    float* __restrict__ logits_out,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int T) {
  moe_router_topk_meta_impl<512, 16, kRouterSplitK>(
      logits_part, logits_out, bias, ids, weights, sorted_ids, src2dst, dst2src, gammas, counts, m_indptr, T);
}

// 1-warp-per-CTA Router TopK for 17 <= T <= 128 (distributes SFU work across T SMs in parallel).
// Prefetches static bias BEFORE PDL wait; bit-exact vs moe_router_topk.
// Grid: (T, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void __launch_bounds__(32) moe_router_topk_1w(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    int T) {
  int const t = blockIdx.x;
  int const lane = threadIdx.x;
  if (t >= T) return;

  const float4 bv = *reinterpret_cast<const float4*>(bias + lane * 4);
  const float b4[4] = {bv.x, bv.y, bv.z, bv.w};

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const float4 lv = *reinterpret_cast<const float4*>(logits + int64_t(t) * kNumExperts + lane * 4);
  const float l4[4] = {lv.x, lv.y, lv.z, lv.w};

  uint64_t keys[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int e = lane * 4 + j;
    float sig = __fdiv_rn(1.0f, 1.0f + expf(-l4[j]));
    float sel = sig + b4[j];
    keys[j] = (uint64_t(ord_f32(sel)) << 16) | uint64_t(kNumExperts - e);
  }

  int pick_e = 0;
  float pick_z = 0.0f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    uint64_t m = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      uint64_t peer = __shfl_xor_sync(0xFFFFFFFFu, m, s);
      if (peer > m) m = peer;
    }
    int my_e = -1;
    float my_z = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (keys[j] == m) {
        my_e = lane * 4 + j;
        my_z = l4[j];
        keys[j] = 0ULL;
      }
    }
    int winner_lane = __ffs(__ballot_sync(0xFFFFFFFFu, my_e >= 0)) - 1;
    int chosen_e = __shfl_sync(0xFFFFFFFFu, my_e, winner_lane);
    float chosen_z = __shfl_sync(0xFFFFFFFFu, my_z, winner_lane);
    if (lane == k) {
      pick_e = chosen_e;
      pick_z = chosen_z;
    }
  }

  float log_p = -INFINITY;
  if (lane < kTopK) {
    log_p = fminf(pick_z, 0.0f) - log1pf(expf(-fabsf(pick_z)));
  }
  float max_lp = log_p;
  max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 1));
  max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 2));
  max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFFFFFFFu, max_lp, 4));

  float s = (lane < kTopK) ? expf(log_p - max_lp) : 0.0f;
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
  float total = __shfl_sync(0xFFFFFFFFu, s, 0);

  if (lane < kTopK) {
    float logsumexp = max_lp + logf(total);
    float w = expf(log_p - logsumexp) * kRouteScale;
    ids[int64_t(t) * kTopK + lane] = pick_e;
    weights[int64_t(t) * kTopK + lane] = w;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncwarp();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Fast single-CTA counting sort for n = T * 8 <= 256 (17 <= T <= 32):
// 1 element/thread, 2 KiB static SMEM, 4-warp exclusive scan (bit-exact vs moe_route_metadata_small).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) moe_route_metadata_t32(
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int n) {
  __shared__ uint16_t s_chunk_counts[8][kNumExperts];
  __shared__ int s_expert_start[kNumExperts + 1];
  __shared__ int s_warp_sums[4];

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const chunks = (n + 31) >> 5;

  if (threadIdx.x < chunks * (kNumExperts / 8)) {
    reinterpret_cast<uint4*>(&s_chunk_counts[0][0])[threadIdx.x] = make_uint4(0, 0, 0, 0);
  }
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  int p = threadIdx.x;
  int e = (p < n) ? ids[p] : kNumExperts;
  float w = (p < n) ? weights[p] : 0.0f;
  __syncthreads();

  int rank = 0;
  if (warp < chunks) {
    unsigned same = same_lanes(e);
    rank = __popc(same & ((1u << lane) - 1));
    if (e < kNumExperts && lane == __ffs(same) - 1) {
      s_chunk_counts[warp][e] = uint16_t(__popc(same));
    }
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int ex = threadIdx.x;
    int sum = 0;
    for (int c = 0; c < chunks; ++c) {
      int cnt = s_chunk_counts[c][ex];
      s_chunk_counts[c][ex] = uint16_t(sum);
      sum += cnt;
    }
    int x = sum;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
      int y = __shfl_up_sync(0xFFFFFFFFu, x, s);
      if (lane >= s) x += y;
    }
    if (lane == 31) s_warp_sums[warp] = x;
    counts[ex] = sum;
    s_expert_start[ex] = x - sum;
  }
  __syncthreads();

  if (warp == 0 && lane < 4) {
    int ws = s_warp_sums[lane];
#pragma unroll
    for (int s = 1; s < 4; s *= 2) {
      int y = __shfl_up_sync(0xFu, ws, s);
      if (lane >= s) ws += y;
    }
    s_warp_sums[lane] = ws;
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int base = s_expert_start[threadIdx.x] + (warp ? s_warp_sums[warp - 1] : 0);
    s_expert_start[threadIdx.x] = base;
    m_indptr[threadIdx.x] = base;
    if (threadIdx.x == 0) {
      s_expert_start[kNumExperts] = s_warp_sums[3];
      m_indptr[kNumExperts] = s_warp_sums[3];
    }
  }
  __syncthreads();

  if (p < n) {
    int dst = s_expert_start[e] + s_chunk_counts[warp][e] + rank;
    sorted_ids[dst] = e;
    dst2src[dst] = p;
    gammas[dst] = w;
    src2dst[p] = dst;
  }
}

// Fast single-CTA counting sort for n = T * 8 <= 512 (33 <= T <= 64):
// 1 element/thread, static SMEM, 4-warp exclusive scan (bit-exact vs moe_route_metadata_small).
// Grid: (1, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void __launch_bounds__(512) moe_route_metadata_t64(
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    int* __restrict__ sorted_ids,
    int* __restrict__ src2dst,
    int* __restrict__ dst2src,
    float* __restrict__ gammas,
    int* __restrict__ counts,
    int* __restrict__ m_indptr,
    int n) {
  __shared__ uint16_t s_chunk_counts[16][kNumExperts];
  __shared__ int s_expert_start[kNumExperts + 1];
  __shared__ int s_warp_sums[4];

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const chunks = (n + 31) >> 5;

  if (threadIdx.x < chunks * (kNumExperts / 8)) {
    reinterpret_cast<uint4*>(&s_chunk_counts[0][0])[threadIdx.x] = make_uint4(0, 0, 0, 0);
  }
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int p = threadIdx.x;
  int e = (p < n) ? ids[p] : kNumExperts;
  float w = (p < n) ? weights[p] : 0.0f;
  __syncthreads();

  int rank = 0;
  if (warp < chunks) {
    unsigned same = same_lanes(e);
    rank = __popc(same & ((1u << lane) - 1));
    if (e < kNumExperts && lane == __ffs(same) - 1) {
      s_chunk_counts[warp][e] = uint16_t(__popc(same));
    }
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int ex = threadIdx.x;
    int sum = 0;
    for (int c = 0; c < chunks; ++c) {
      int cnt = s_chunk_counts[c][ex];
      s_chunk_counts[c][ex] = uint16_t(sum);
      sum += cnt;
    }
    int x = sum;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
      int y = __shfl_up_sync(0xFFFFFFFFu, x, s);
      if (lane >= s) x += y;
    }
    if (lane == 31) s_warp_sums[warp] = x;
    counts[ex] = sum;
    s_expert_start[ex] = x - sum;
  }
  __syncthreads();

  if (warp == 0 && lane < 4) {
    int ws = s_warp_sums[lane];
#pragma unroll
    for (int s = 1; s < 4; s *= 2) {
      int y = __shfl_up_sync(0xFu, ws, s);
      if (lane >= s) ws += y;
    }
    s_warp_sums[lane] = ws;
  }
  __syncthreads();

  if (threadIdx.x < kNumExperts) {
    int base = s_expert_start[threadIdx.x] + (warp ? s_warp_sums[warp - 1] : 0);
    s_expert_start[threadIdx.x] = base;
    m_indptr[threadIdx.x] = base;
    if (threadIdx.x == 0) {
      s_expert_start[kNumExperts] = s_warp_sums[3];
      m_indptr[kNumExperts] = s_warp_sums[3];
    }
  }
  __syncthreads();

  if (p < n) {
    int dst = s_expert_start[e] + s_chunk_counts[warp][e] + rank;
    sorted_ids[dst] = e;
    dst2src[dst] = p;
    gammas[dst] = w;
    src2dst[p] = dst;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
