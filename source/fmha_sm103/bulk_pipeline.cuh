#pragma once
// Stages 1 and 3 of the SM103 bulk path (see bulk_contract.cuh), a naive stage 2, and the host driver.
//
// Gather and combine read seqlen from SeqLens[0] on the device and derive kmax / ks in-kernel
// (split_for: S is a compile-time constant, ks = round_up(ceil_div(kmax, S), 128)). Their grids depend
// only on tokens (combine) or nothing (gather), so a runtime can fix them at load:
//   kern_bulk_gather_s<S>  (KVState, BlockTable, SeqLens, Kd, Vd, tokens, max_keys)         grid (kGatherGrid, 2) x 512
//   kern_bulk_combine_s<S> (OSplit, LseSplit, SeqLens, OBulk, LseBulk, tokens, max_keys)  grid (ceil(tokens*24/8)) x 256
// Both start with griddepcontrol.wait, so they are PDL-safe. Rows with bulk_keys(r) == 0 are never written.
// Kd / Vd hold max_keys + S * 128 rows; a chunk with kmax > max_keys is skipped by every stage (the caller
// runs another bulk kernel for it).
#include "bulk_contract.cuh"
#include "../fp8_bf16.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

namespace bulk {

using bf16 = __nv_bfloat16;

using FmhaFn = cudaError_t (*)(const bf16* q, const bf16* kd, const bf16* vd, float* o_split, float* lse_split,
                               int tokens, int past, int seqlen_k, Split split, float scale, void* workspace,
                               cudaStream_t stream);

constexpr float kLog2e = 1.4426950408889634f;
constexpr int kKvRow = kKvHeads * kHeadDim;  // bf16 elements per dense key row

__host__ __device__ inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ inline int round_up(int a, int b) { return ceil_div(a, b) * b; }

__host__ __device__ inline Split split_for(int tokens, int seqlen_k, int s) {
  const int kmax = tokens > 0 ? bulk_keys(tokens - 1, seqlen_k - tokens, seqlen_k) : 0;
  return Split{kmax, round_up(ceil_div(kmax, s), kAlign), s};
}

// Worst case over seqlen for a fixed allocation (kmax <= max_keys).
inline Split max_split(int s, int max_keys = kMaxKeys) { return Split{max_keys, round_up(ceil_div(max_keys, s), kAlign), s}; }

struct Scratch {
  bf16* kd;
  bf16* vd;
  float* o_split;
  float* lse_split;
  void* workspace;
};

namespace detail {
constexpr size_t kScratchAlign = 256;
inline size_t align_up(size_t x) { return (x + kScratchAlign - 1) / kScratchAlign * kScratchAlign; }
inline size_t kv_bytes(Split sp) { return static_cast<size_t>(sp.s) * sp.ks * kKvRow * sizeof(bf16); }
inline size_t o_bytes(int tokens, Split sp) { return static_cast<size_t>(sp.s) * tokens * kHeads * kHeadDim * 4; }
inline size_t lse_bytes(int tokens, Split sp) { return static_cast<size_t>(sp.s) * tokens * kHeads * 4; }
}  // namespace detail

inline size_t scratch_bytes(int tokens, Split sp, size_t workspace_bytes = 0) {
  using namespace detail;
  return 2 * align_up(kv_bytes(sp)) + align_up(o_bytes(tokens, sp)) + align_up(lse_bytes(tokens, sp)) +
         align_up(workspace_bytes);
}

inline Scratch carve_scratch(void* base, int tokens, Split sp) {
  using namespace detail;
  auto* p = static_cast<uint8_t*>(base);
  auto* kd = reinterpret_cast<bf16*>(p);
  auto* vd = reinterpret_cast<bf16*>(p += align_up(kv_bytes(sp)));
  auto* o = reinterpret_cast<float*>(p += align_up(kv_bytes(sp)));
  auto* lse = reinterpret_cast<float*>(p += align_up(o_bytes(tokens, sp)));
  return Scratch{kd, vd, o, lse, p + align_up(lse_bytes(tokens, sp))};
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// ---------------------------------------------------------------- stage 1: gather

constexpr int kGatherThreads = 512;
constexpr int kGatherGrid = kMaxKeys / kPage;                  // CTAs per K|V; grid-strides past it
constexpr int kPageChunks = kKvHeads * kPage * kHeadDim / 32;  // 32 B FP8 chunks per (page, K|V)

struct U32B {
  uint4 lo, hi;
};

__device__ __forceinline__ U32B ld_stream_32b(const void* p) {
  U32B v;
  asm volatile("ld.global.nc.L1::no_allocate.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w), "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z),
                 "=r"(v.hi.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_32b(void* p, U32B v) {
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               :: "l"(p), "r"(v.lo.x), "r"(v.lo.y), "r"(v.lo.z), "r"(v.lo.w), "r"(v.hi.x), "r"(v.hi.y), "r"(v.hi.z),
                  "r"(v.hi.w)
               : "memory");
}

__device__ __forceinline__ uint2 e4m3x4_to_bf16x4(uint32_t w) {
  return make_uint2(kern_e4m3x2_to_bf16x2(static_cast<uint16_t>(w)), kern_e4m3x2_to_bf16x2(static_cast<uint16_t>(w >> 16)));
}

__device__ __forceinline__ U32B e4m3x16_to_bf16x16(uint4 w) {
  const uint2 a = e4m3x4_to_bf16x4(w.x), b = e4m3x4_to_bf16x4(w.y), c = e4m3x4_to_bf16x4(w.z), d = e4m3x4_to_bf16x4(w.w);
  return U32B{make_uint4(a.x, a.y, b.x, b.y), make_uint4(c.x, c.y, d.x, d.y)};
}

// src [8 heads][64 tok][128] e4m3 -> out [64 tok][8 heads][128] bf16; 32 B in, 64 B out per chunk.
__device__ __forceinline__ void gather_page(const uint8_t* __restrict__ src, bf16* __restrict__ out) {
  constexpr int kPer = kPageChunks / kGatherThreads;
  U32B v[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) v[i] = ld_stream_32b(src + (i * kGatherThreads + threadIdx.x) * 32);
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = i * kGatherThreads + threadIdx.x;
    const int head = c >> 8, tok = (c >> 2) & (kPage - 1), c32 = c & 3;
    bf16* dst = out + (tok * kKvHeads + head) * kHeadDim + c32 * 32;
    st_32b(dst, e4m3x16_to_bf16x16(v[i].lo));
    st_32b(dst + 16, e4m3x16_to_bf16x16(v[i].hi));
  }
}

__device__ __forceinline__ void zero_page(bf16* __restrict__ out) {
  const U32B z{make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
#pragma unroll
  for (int i = 0; i < kPage * kKvRow / 16 / kGatherThreads; ++i) st_32b(out + (i * kGatherThreads + threadIdx.x) * 16, z);
}

// blockIdx.y: 0 = K, 1 = V. Dense pages [0, kmax/64) gathered, [kmax/64, S*ks/64) zero-filled.
template <int S>
__device__ __forceinline__ void gather_impl(const uint8_t* __restrict__ kv_state, const int* __restrict__ block_table,
                                            const int* __restrict__ seq_lens, bf16* __restrict__ kd,
                                            bf16* __restrict__ vd, int tokens, int max_keys) {
  pdl_wait();
  const Split sp = split_for(tokens, seq_lens[0], S);
  const int half = blockIdx.y;
  bf16* base = half ? vd : kd;
  const int64_t kv_off = half * kStrideKvHalf;
  const int pages = sp.kmax > max_keys ? 0 : S * sp.ks / kPage;
  for (int page = blockIdx.x; page < pages; page += gridDim.x) {
    bf16* out = base + static_cast<int64_t>(page) * kPage * kKvRow;
    if (page < sp.kmax / kPage)
      gather_page(kv_state + static_cast<int64_t>(max(block_table[page], 0)) * kStrideKvBlk + kv_off, out);
    else
      zero_page(out);
  }
  pdl_launch();
}

// ---------------------------------------------------------------- stage 3: combine

constexpr int kCombineThreads = 256;  // one warp per (row, head), 4 dims per lane

template <int S>
__device__ __forceinline__ void combine_impl(const float* __restrict__ o_split, const float* __restrict__ lse_split,
                                             const int* __restrict__ seq_lens, float* __restrict__ o_bulk,
                                             float* __restrict__ lse_bulk, int tokens, int max_keys) {
  pdl_wait();
  const int seqlen_k = seq_lens[0];
  const int pair = blockIdx.x * (kCombineThreads / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int r = pair / kHeads;
  if (r >= tokens || split_for(tokens, seqlen_k, S).kmax > max_keys || bulk_keys(r, seqlen_k - tokens, seqlen_k) == 0)
    return;
  const int64_t row = static_cast<int64_t>(r) * kHeads + pair % kHeads;
  const int64_t plane = static_cast<int64_t>(tokens) * kHeads;

  float ls[S];
  float m = -INFINITY;
#pragma unroll
  for (int s = 0; s < S; ++s) m = fmaxf(m, ls[s] = __ldg(lse_split + s * plane + row));
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float lse = -INFINITY;
  if (m != -INFINITY) {
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < S; ++s) sum += exp2f(ls[s] - m);
    lse = m + log2f(sum);
#pragma unroll
    for (int s = 0; s < S; ++s) {
      if (ls[s] == -INFINITY) continue;
      const float w = exp2f(ls[s] - lse);
      const float4 o = __ldcs(reinterpret_cast<const float4*>(o_split + (s * plane + row) * kHeadDim) + lane);
      acc = make_float4(fmaf(w, o.x, acc.x), fmaf(w, o.y, acc.y), fmaf(w, o.z, acc.z), fmaf(w, o.w, acc.w));
    }
  }
  reinterpret_cast<float4*>(o_bulk + row * kHeadDim)[lane] = acc;
  if (lane == 0) lse_bulk[row] = lse;
}

}  // namespace bulk

#define KERN_BULK_STAGE_KERNELS(S)                                                                                   \
  extern "C" __global__ void __launch_bounds__(bulk::kGatherThreads, 4) kern_bulk_gather_s##S(                       \
      const uint8_t* __restrict__ KVState, const int* __restrict__ BlockTable, const int* __restrict__ SeqLens,      \
      bulk::bf16* __restrict__ Kd, bulk::bf16* __restrict__ Vd, int num_tokens, int max_keys) {                      \
    bulk::gather_impl<S>(KVState, BlockTable, SeqLens, Kd, Vd, num_tokens, max_keys);                                \
  }                                                                                                                  \
  extern "C" __global__ void __launch_bounds__(bulk::kCombineThreads) kern_bulk_combine_s##S(                       \
      const float* __restrict__ OSplit, const float* __restrict__ LseSplit, const int* __restrict__ SeqLens,         \
      float* __restrict__ OBulk, float* __restrict__ LseBulk, int num_tokens, int max_keys) {                       \
    bulk::combine_impl<S>(OSplit, LseSplit, SeqLens, OBulk, LseBulk, num_tokens, max_keys);                          \
  }

KERN_BULK_STAGE_KERNELS(1)
KERN_BULK_STAGE_KERNELS(2)
KERN_BULK_STAGE_KERNELS(3)
KERN_BULK_STAGE_KERNELS(4)

namespace bulk {

struct StageKernels {
  decltype(&kern_bulk_gather_s1) gather;
  decltype(&kern_bulk_combine_s1) combine;
};

inline const StageKernels* stage_kernels(int s) {
  static const StageKernels table[] = {{kern_bulk_gather_s1, kern_bulk_combine_s1},
                                       {kern_bulk_gather_s2, kern_bulk_combine_s2},
                                       {kern_bulk_gather_s3, kern_bulk_combine_s3},
                                       {kern_bulk_gather_s4, kern_bulk_combine_s4}};
  return s >= 1 && s <= 4 ? &table[s - 1] : nullptr;
}

inline cudaError_t gather(const uint8_t* kv_state, const int* block_table, const int* seq_lens, bf16* kd, bf16* vd,
                          int tokens, int s, cudaStream_t stream) {
  const StageKernels* k = stage_kernels(s);
  if (!k) return cudaErrorInvalidValue;
  k->gather<<<dim3(kGatherGrid, 2), kGatherThreads, 0, stream>>>(kv_state, block_table, seq_lens, kd, vd, tokens,
                                                                  kMaxKeys);
  return cudaGetLastError();
}

inline cudaError_t combine(const float* o_split, const float* lse_split, const int* seq_lens, float* o_bulk,
                           float* lse_bulk, int tokens, int s, cudaStream_t stream) {
  const StageKernels* k = stage_kernels(s);
  if (!k) return cudaErrorInvalidValue;
  k->combine<<<ceil_div(tokens * kHeads, kCombineThreads / 32), kCombineThreads, 0, stream>>>(
      o_split, lse_split, seq_lens, o_bulk, lse_bulk, tokens, kMaxKeys);
  return cudaGetLastError();
}

// ---------------------------------------------------------------- stage 2 stand-in: fp32 SIMT flash attention

namespace naive {
constexpr int kBM = 64, kBN = 64, kThreads = 256, kPStride = kBN + 4;
constexpr int kSmem = (2 * kHeadDim * kBM + kBN * kHeadDim + kBM * kPStride) * 4;
static_assert(kAlign % kBM == 0, "a row tile must share one bulk bound");

// grid (ceil(tokens/64), 24, S). ROUND_P rounds P to bf16 for P@V (the SM120 reference's numerics). Thread (ty, tx) owns rows ty*4..+3; score cols tx*4..+3; O cols tx*4.., 64+tx*4..
template <bool ROUND_P>
__device__ __forceinline__ void fmha_body(
    const bf16* __restrict__ q, const bf16* __restrict__ kd, const bf16* __restrict__ vd, float* __restrict__ o_split,
    float* __restrict__ lse_split, int tokens, int past, int seqlen_k, Split sp, float scale,
    const int* __restrict__ seq_lens) {
  if (seq_lens != nullptr) {
    seqlen_k = seq_lens[0];
    past = seqlen_k - tokens;
    sp = split_for(tokens, seqlen_k, sp.s);
  }
  extern __shared__ float4 smem4[];
  float* qt = reinterpret_cast<float*>(smem4);  // [128][64]
  float* kt = qt + kHeadDim * kBM;              // [128][64]
  float* vs = kt + kHeadDim * kBN;              // [64][128]
  float* ps = vs + kBN * kHeadDim;              // [64][68]
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = blockIdx.x * kBM, head = blockIdx.y, kvh = head / (kHeads / kKvHeads), s = blockIdx.z;
  const int k_lo = s * sp.ks;
  const int k_hi = min(min(k_lo + sp.ks, sp.kmax), bulk_keys(m0, past, seqlen_k));
  const float qk_scale = scale * kLog2e;

  auto bf8_to_f32 = [](uint4 u, float* f) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      f[2 * j] = __uint_as_float(w[j] << 16);
      f[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
    }
  };

  for (int i = tid; i < kBM * kHeadDim / 8; i += kThreads) {
    const int r = i >> 4, d0 = (i & 15) * 8, tok = m0 + r;
    float f[8];
    bf8_to_f32(tok < tokens ? *reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(tok) * kHeads + head) * kHeadDim + d0)
                            : make_uint4(0, 0, 0, 0),
               f);
#pragma unroll
    for (int j = 0; j < 8; ++j) qt[(d0 + j) * kBM + r] = f[j];
  }

  float acc[4][8] = {};
  float m[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) m[i] = -INFINITY, l[i] = 0.f;

  for (int k0 = k_lo; k0 < k_hi; k0 += kBN) {
    __syncthreads();
    for (int i = tid; i < kBN * kHeadDim / 8; i += kThreads) {
      const int r = i >> 4, d0 = (i & 15) * 8;
      const int64_t off = (static_cast<int64_t>(k0 + r) * kKvHeads + kvh) * kHeadDim + d0;
      float f[8];
      bf8_to_f32(*reinterpret_cast<const uint4*>(kd + off), f);
#pragma unroll
      for (int j = 0; j < 8; ++j) kt[(d0 + j) * kBN + r] = f[j];
      bf8_to_f32(*reinterpret_cast<const uint4*>(vd + off), vs + r * kHeadDim + d0);
    }
    __syncthreads();

    float sc[4][4] = {};
#pragma unroll 8
    for (int d = 0; d < kHeadDim; ++d) {
      const float4 a = *reinterpret_cast<const float4*>(qt + d * kBM + ty * 4);
      const float4 b = *reinterpret_cast<const float4*>(kt + d * kBN + tx * 4);
      const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[i][j] = fmaf(av[i], bv[j], sc[i][j]);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float tmax = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sc[i][j] = (k0 + tx * 4 + j < k_hi) ? sc[i][j] * qk_scale : -INFINITY;
        tmax = fmaxf(tmax, sc[i][j]);
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
      const float mn = fmaxf(m[i], tmax);
      const float alpha = mn == -INFINITY ? 1.f : exp2f(m[i] - mn);
      float psum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p = sc[i][j] == -INFINITY ? 0.f : exp2f(sc[i][j] - mn);
        ps[(ty * 4 + i) * kPStride + tx * 4 + j] = ROUND_P ? __bfloat162float(__float2bfloat16_rn(p)) : p;
        psum += p;
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
      l[i] = fmaf(l[i], alpha, psum);
      m[i] = mn;
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[i][c] *= alpha;
    }
    __syncthreads();

#pragma unroll 4
    for (int k = 0; k < kBN; ++k) {
      const float4 v0 = *reinterpret_cast<const float4*>(vs + k * kHeadDim + tx * 4);
      const float4 v1 = *reinterpret_cast<const float4*>(vs + k * kHeadDim + 64 + tx * 4);
      const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float p = ps[(ty * 4 + i) * kPStride + k];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[i][c] = fmaf(p, vv[c], acc[i][c]);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int tok = m0 + ty * 4 + i;
    if (tok >= tokens) continue;
    const int64_t row = (static_cast<int64_t>(s) * tokens + tok) * kHeads + head;
    const float inv = l[i] == 0.f ? 0.f : 1.f / l[i];
    float* dst = o_split + row * kHeadDim;
    *reinterpret_cast<float4*>(dst + tx * 4) = make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
    *reinterpret_cast<float4*>(dst + 64 + tx * 4) = make_float4(acc[i][4] * inv, acc[i][5] * inv, acc[i][6] * inv, acc[i][7] * inv);
    if (tx == 0) lse_split[row] = l[i] == 0.f ? -INFINITY : m[i] + log2f(l[i]);
  }
}

template <bool ROUND_P>
__global__ void __launch_bounds__(kThreads) fmha_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ kd, const bf16* __restrict__ vd, float* __restrict__ o_split,
    float* __restrict__ lse_split, int tokens, int past, int seqlen_k, Split sp, float scale,
    const int* __restrict__ seq_lens) {
  fmha_body<ROUND_P>(q, kd, vd, o_split, lse_split, tokens, past, seqlen_k, sp, scale, seq_lens);
}
}  // namespace naive

template <bool ROUND_P = false>
inline cudaError_t fmha_naive(const bf16* q, const bf16* kd, const bf16* vd, float* o_split, float* lse_split, int tokens,
                              int past, int seqlen_k, Split sp, float scale, void*, cudaStream_t stream) {
  static const cudaError_t attr =
      cudaFuncSetAttribute(naive::fmha_kernel<ROUND_P>, cudaFuncAttributeMaxDynamicSharedMemorySize, naive::kSmem);
  if (attr != cudaSuccess) return attr;
  naive::fmha_kernel<ROUND_P><<<dim3(ceil_div(tokens, naive::kBM), kHeads, sp.s), naive::kThreads, naive::kSmem, stream>>>(
      q, kd, vd, o_split, lse_split, tokens, past, seqlen_k, sp, scale, nullptr);
  return cudaGetLastError();
}

// ---------------------------------------------------------------- driver

// Same inputs as kern_rel_full_prefill_bulk_bf16_m128_sm120 (SeqLens on device) plus seqlen_k on the host for the
// stage-2 hook. split must equal split_for(tokens, seqlen_k, split.s); scratch sized by scratch_bytes(tokens, split)
// or, for a fixed allocation, scratch_bytes(max_tokens, max_split(S)).
inline cudaError_t pipeline_run(const bf16* q, const uint8_t* kv_state, const int* block_table, const int* seq_lens,
                                int seqlen_k, float* o_bulk, float* lse_bulk, int tokens, float scale,
                                const Scratch& scr, Split sp, FmhaFn fmha, cudaStream_t stream = 0) {
  if (sp.kmax == 0) return cudaSuccess;
  cudaError_t e = gather(kv_state, block_table, seq_lens, scr.kd, scr.vd, tokens, sp.s, stream);
  if (e == cudaSuccess)
    e = fmha(q, scr.kd, scr.vd, scr.o_split, scr.lse_split, tokens, seqlen_k - tokens, seqlen_k, sp, scale,
             scr.workspace, stream);
  if (e == cudaSuccess) e = combine(scr.o_split, scr.lse_split, seq_lens, o_bulk, lse_bulk, tokens, sp.s, stream);
  return e;
}

}  // namespace bulk

inline cudaError_t bulk_fmha_naive(const bulk::bf16* q, const bulk::bf16* kd, const bulk::bf16* vd, float* o_split,
                                   float* lse_split, int tokens, int past, int seqlen_k, bulk::Split split, float scale,
                                   void* workspace, cudaStream_t stream) {
  return bulk::fmha_naive(q, kd, vd, o_split, lse_split, tokens, past, seqlen_k, split, scale, workspace, stream);
}

inline size_t bulk_scratch_bytes(int tokens, bulk::Split split, size_t workspace_bytes = 0) {
  return bulk::scratch_bytes(tokens, split, workspace_bytes);
}

inline cudaError_t bulk_pipeline_run(const bulk::bf16* q, const uint8_t* kv_state, const int* block_table,
                                     const int* seq_lens, int seqlen_k, float* o_bulk, float* lse_bulk, int tokens,
                                     float scale, const bulk::Scratch& scratch, bulk::Split split,
                                     bulk::FmhaFn fmha = bulk_fmha_naive, cudaStream_t stream = 0) {
  return bulk::pipeline_run(q, kv_state, block_table, seq_lens, seqlen_k, o_bulk, lse_bulk, tokens, scale, scratch,
                            split, fmha, stream);
}
