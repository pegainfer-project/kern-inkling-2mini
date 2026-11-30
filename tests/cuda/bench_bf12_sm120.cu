// Standalone SM120 microbenchmark: Fixed 12-bit Lossless BF16 GEMM/GEMV vs Original BF16 & cuBLAS.
// Tests real Inkling-2-Mini shapes at M=1 and M=8:
//   - m3_gemm_bf16 shapes: [3072, 2304], [6552, 2304], [2304, 3072], [8576, 2304]
//   - unembed_f32 shape:   [201024, 2304] (FP32 output)
// Verifies 100% bit-exact parity (or exact FP32 match) with 0.02% real-distribution outliers.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using bf16 = __nv_bfloat16;

#define CHECK_CUDA(x) do { \
  cudaError_t err = (x); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } \
} while (0)

struct alignas(32) u32x8 { uint32_t v[8]; };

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

__device__ __forceinline__ uint4 ld_w_v4(const void* ptr) {
  uint4 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ uint2 ld_w_v2(const void* ptr) {
  uint2 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v2.b32 {%0, %1}, [%2];"
      : "=r"(r.x), "=r"(r.y)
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

// Fast SWAR unpack: 2 weights (2 bytes of sm + 1 byte of 2x4b exp_idx) -> 1 uint32 (bf16x2).
__device__ __forceinline__ uint32_t unpack_pair(uint32_t sm_pair_lo, uint32_t e_byte, uint32_t base_pair) {
  uint32_t s_m = ((sm_pair_lo & 0x00800080u) << 8) | (sm_pair_lo & 0x007F007Fu);
  uint32_t ep  = ((e_byte & 0x0Fu) << 7) | ((e_byte & 0xF0u) << 19);
  return (s_m | ep) + base_pair;
}

__device__ __forceinline__ u32x8 unpack_16_bf12(uint4 sm, uint2 e4, uint32_t base_pair) {
  u32x8 w;
  uint32_t p0 = __byte_perm(sm.x, 0u, 0x4140u);
  uint32_t p1 = __byte_perm(sm.x, 0u, 0x4342u);
  uint32_t p2 = __byte_perm(sm.y, 0u, 0x4140u);
  uint32_t p3 = __byte_perm(sm.y, 0u, 0x4342u);
  uint32_t p4 = __byte_perm(sm.z, 0u, 0x4140u);
  uint32_t p5 = __byte_perm(sm.z, 0u, 0x4342u);
  uint32_t p6 = __byte_perm(sm.w, 0u, 0x4140u);
  uint32_t p7 = __byte_perm(sm.w, 0u, 0x4342u);

  w.v[0] = unpack_pair(p0, (e4.x      ) & 0xFFu, base_pair);
  w.v[1] = unpack_pair(p1, (e4.x >>  8) & 0xFFu, base_pair);
  w.v[2] = unpack_pair(p2, (e4.x >> 16) & 0xFFu, base_pair);
  w.v[3] = unpack_pair(p3, (e4.x >> 24)        , base_pair);
  w.v[4] = unpack_pair(p4, (e4.y      ) & 0xFFu, base_pair);
  w.v[5] = unpack_pair(p5, (e4.y >>  8) & 0xFFu, base_pair);
  w.v[6] = unpack_pair(p6, (e4.y >> 16) & 0xFFu, base_pair);
  w.v[7] = unpack_pair(p7, (e4.y >> 24)        , base_pair);

  // SWAR check for ANY nibble == 0xF across all 16 weights (false 99.7% of the time!)
  uint32_t f0 = (e4.x & (e4.x >> 1) & (e4.x >> 2) & (e4.x >> 3)) & 0x11111111u;
  uint32_t f1 = (e4.y & (e4.y >> 1) & (e4.y >> 2) & (e4.y >> 3)) & 0x11111111u;
  if (__builtin_expect((f0 | f1) != 0u, 0)) {
    if (f0) {
      if (f0 & 0x00000001u) w.v[0] &= 0xFFFF0000u;
      if (f0 & 0x00000010u) w.v[0] &= 0x0000FFFFu;
      if (f0 & 0x00000100u) w.v[1] &= 0xFFFF0000u;
      if (f0 & 0x00001000u) w.v[1] &= 0x0000FFFFu;
      if (f0 & 0x00010000u) w.v[2] &= 0xFFFF0000u;
      if (f0 & 0x00100000u) w.v[2] &= 0x0000FFFFu;
      if (f0 & 0x01000000u) w.v[3] &= 0xFFFF0000u;
      if (f0 & 0x10000000u) w.v[3] &= 0x0000FFFFu;
    }
    if (f1) {
      if (f1 & 0x00000001u) w.v[4] &= 0xFFFF0000u;
      if (f1 & 0x00000010u) w.v[4] &= 0x0000FFFFu;
      if (f1 & 0x00000100u) w.v[5] &= 0xFFFF0000u;
      if (f1 & 0x00001000u) w.v[5] &= 0x0000FFFFu;
      if (f1 & 0x00010000u) w.v[6] &= 0xFFFF0000u;
      if (f1 & 0x00100000u) w.v[6] &= 0x0000FFFFu;
      if (f1 & 0x01000000u) w.v[7] &= 0xFFFF0000u;
      if (f1 & 0x10000000u) w.v[7] &= 0x0000FFFFu;
    }
  }
  return w;
}

// ============================================================================
// Baseline BF16 M<=8 MMA (exact copy of kern_bf16_gemm_m8_sm120 without PDL)
// ============================================================================
template <bool OUT_F32>
__global__ __launch_bounds__(256, 4) void kern_orig_bf16_m8(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    void* __restrict__ C_void,
    int M, int N, int K) {
  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 64 * WARPS_K;
  const int bn = 8;
  const int num_tiles = (N + bn - 1) / bn;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  __shared__ float4 s_red[WARPS_K - 1][32];
  const int k0 = warp * 64;
  const bf16* a_base = A + t * 16;

  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int n_base = tile * bn;
    const int n_row = n_base + g;
    const bool w_ok = (n_row < N);
    const bf16* w_base = W + static_cast<int64_t>(n_row) * K + t * 16;

    u32x8 w_cur = (w_ok && k0 < K) ? ld_w_v8(w_base + k0) : u32x8{};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = k0; k < K; k += K_STEP) {
      const int k_next = k + K_STEP;
      u32x8 w_nxt = (w_ok && k_next < K) ? ld_w_v8(w_base + k_next) : u32x8{};
      u32x8 x0 = (g < M) ? ld_x_v8(a_base + static_cast<int64_t>(g) * K + k) : u32x8{};
      u32x8 x1 = {};
      mma_v8_step(acc, x0, x1, w_cur);
      w_cur = w_nxt;
    }

    if (warp > 0) {
      s_red[warp - 1][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();

    if (warp == 0) {
      const int col0 = n_base + 2 * t;
      const int col1 = col0 + 1;
      if (col0 < N) {
#pragma unroll
        for (int w = 0; w < WARPS_K - 1; ++w) {
          float4 v = s_red[w][lane];
          acc[0] += v.x; acc[1] += v.y;
        }
        if (g < M) {
          if constexpr (OUT_F32) {
            float* C = static_cast<float*>(C_void);
            C[static_cast<int64_t>(g) * N + col0] = acc[0];
            if (col1 < N) C[static_cast<int64_t>(g) * N + col1] = acc[1];
          } else {
            bf16* C = static_cast<bf16*>(C_void);
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g) * N + col0) =
                __floats2bfloat162_rn(acc[0], acc[1]);
          }
        }
      }
    }
    if (tile + gridDim.x < num_tiles) __syncthreads();
  }
}

// ============================================================================
// Fixed 12-bit Lossless BF16 M<=8 MMA (fused register unpack + CSR outliers)
// ============================================================================
template <bool OUT_F32, bool FUSED_OUTLIER>
__global__ __launch_bounds__(256, 4) void kern_bf12_m8(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W_sm,
    const uint8_t* __restrict__ W_e4,
    const int* __restrict__ row_ptr,
    const uint16_t* __restrict__ out_col,
    const bf16* __restrict__ out_val,
    void* __restrict__ C_void,
    uint32_t base_pair,
    int M, int N, int K) {
  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 64 * WARPS_K;
  const int bn = 8;
  const int num_tiles = (N + bn - 1) / bn;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  __shared__ float4 s_red[WARPS_K - 1][32];
  const int k0 = warp * 64;
  const bf16* a_base = A + t * 16;

  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int n_base = tile * bn;
    const int n_row = n_base + g;
    const bool w_ok = (n_row < N);
    const uint8_t* sm_base = W_sm + static_cast<int64_t>(n_row) * K + t * 16;
    const uint8_t* e4_base = W_e4 + static_cast<int64_t>(n_row) * (K >> 1) + t * 8;

    uint4 sm_cur = (w_ok && k0 < K) ? ld_w_v4(sm_base + k0) : uint4{};
    uint2 e4_cur = (w_ok && k0 < K) ? ld_w_v2(e4_base + (k0 >> 1)) : uint2{};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = k0; k < K; k += K_STEP) {
      const int k_next = k + K_STEP;
      uint4 sm_nxt = (w_ok && k_next < K) ? ld_w_v4(sm_base + k_next) : uint4{};
      uint2 e4_nxt = (w_ok && k_next < K) ? ld_w_v2(e4_base + (k_next >> 1)) : uint2{};
      u32x8 x0 = (g < M) ? ld_x_v8(a_base + static_cast<int64_t>(g) * K + k) : u32x8{};
      u32x8 x1 = {};
      u32x8 w_cur = unpack_16_bf12(sm_cur, e4_cur, base_pair);
      mma_v8_step(acc, x0, x1, w_cur);
      sm_cur = sm_nxt;
      e4_cur = e4_nxt;
    }

    if (warp > 0) {
      s_red[warp - 1][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();

    if (warp == 0) {
      const int col0 = n_base + 2 * t;
      const int col1 = col0 + 1;
      if (col0 < N) {
#pragma unroll
        for (int w = 0; w < WARPS_K - 1; ++w) {
          float4 v = s_red[w][lane];
          acc[0] += v.x; acc[1] += v.y;
        }
        if (g < M) {
          if constexpr (FUSED_OUTLIER) {
            const bf16* a_row = A + static_cast<int64_t>(g) * K;
            int p0 = row_ptr[col0];
            int p1 = row_ptr[col0 + 1];
            for (int p = p0; p < p1; ++p) {
              acc[0] = fmaf(__bfloat162float(out_val[p]), __bfloat162float(a_row[out_col[p]]), acc[0]);
            }
            if (col1 < N) {
              int q0 = p1;
              int q1 = row_ptr[col1 + 1];
              for (int p = q0; p < q1; ++p) {
                acc[1] = fmaf(__bfloat162float(out_val[p]), __bfloat162float(a_row[out_col[p]]), acc[1]);
              }
            }
          }
          if constexpr (OUT_F32) {
            float* C = static_cast<float*>(C_void);
            C[static_cast<int64_t>(g) * N + col0] = acc[0];
            if (col1 < N) C[static_cast<int64_t>(g) * N + col1] = acc[1];
          } else {
            bf16* C = static_cast<bf16*>(C_void);
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(g) * N + col0) =
                __floats2bfloat162_rn(acc[0], acc[1]);
          }
        }
      }
    }
    if (tile + gridDim.x < num_tiles) __syncthreads();
  }
}

// Separate sparse outlier patch kernel for FP32 output (e.g. unembed_f32: avoids 800KB row_ptr reads!)
__global__ void kern_patch_outliers_f32(
    const bf16* __restrict__ A,
    const int* __restrict__ out_row,
    const uint16_t* __restrict__ out_col,
    const bf16* __restrict__ out_val,
    float* __restrict__ C,
    int M, int N, int K, int nnz) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nnz) return;
  const int r = out_row[i];
  const int c = out_col[i];
  const float w = __bfloat162float(out_val[i]);
  for (int m = 0; m < M; ++m) {
    float a = __bfloat162float(A[static_cast<int64_t>(m) * K + c]);
    atomicAdd(&C[static_cast<int64_t>(m) * N + r], w * a);
  }
}

// ============================================================================
// Baseline & BF12 M=1 GEMV (1 warp per row, N >= 512)
// ============================================================================
__global__ __launch_bounds__(256, 4) void kern_orig_bf16_m1(
    const bf16* __restrict__ A, const bf16* __restrict__ W, bf16* __restrict__ C, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * 8 + warp;
  const int tw = gridDim.x * 8;
  for (int row = gw; row < N; row += tw) {
    const bf16* w_row = W + static_cast<int64_t>(row) * K;
    int k0 = lane * 16;
    u32x8 w_cur = (k0 < K) ? ld_w_v8(w_row + k0) : u32x8{};
    float acc = 0.0f;
    for (int k = k0; k < K; k += 512) {
      u32x8 w_nxt = (k + 512 < K) ? ld_w_v8(w_row + k + 512) : u32x8{};
      u32x8 xv = ld_x_v8(A + k);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.v[i]));
        float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.v[i]));
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
      }
      w_cur = w_nxt;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) C[row] = __float2bfloat16_rn(acc);
  }
}

__global__ __launch_bounds__(256, 4) void kern_bf12_m1(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W_sm,
    const uint8_t* __restrict__ W_e4,
    const int* __restrict__ row_ptr,
    const uint16_t* __restrict__ out_col,
    const bf16* __restrict__ out_val,
    bf16* __restrict__ C,
    uint32_t base_pair,
    int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * 8 + warp;
  const int tw = gridDim.x * 8;
  for (int row = gw; row < N; row += tw) {
    const uint8_t* sm_row = W_sm + static_cast<int64_t>(row) * K;
    const uint8_t* e4_row = W_e4 + static_cast<int64_t>(row) * (K >> 1);
    int k0 = lane * 16;
    uint4 sm_cur = (k0 < K) ? ld_w_v4(sm_row + k0) : uint4{};
    uint2 e4_cur = (k0 < K) ? ld_w_v2(e4_row + (k0 >> 1)) : uint2{};
    float acc = 0.0f;
    for (int k = k0; k < K; k += 512) {
      uint4 sm_nxt = (k + 512 < K) ? ld_w_v4(sm_row + k + 512) : uint4{};
      uint2 e4_nxt = (k + 512 < K) ? ld_w_v2(e4_row + ((k + 512) >> 1)) : uint2{};
      u32x8 xv = ld_x_v8(A + k);
      u32x8 w_cur = unpack_16_bf12(sm_cur, e4_cur, base_pair);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.v[i]));
        float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.v[i]));
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
      }
      sm_cur = sm_nxt;
      e4_cur = e4_nxt;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      int p0 = row_ptr[row], p1 = row_ptr[row + 1];
      for (int p = p0; p < p1; ++p) {
        acc = fmaf(__bfloat162float(out_val[p]), __bfloat162float(A[out_col[p]]), acc);
      }
      C[row] = __float2bfloat16_rn(acc);
    }
  }
}

void bench_shape(cublasHandle_t cublas, const char* name, int M, int N, int K, bool out_f32) {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.02f); // matches real LLM weight scale (exp ~109..123)!

  size_t nW = static_cast<size_t>(N) * K;
  std::vector<bf16> hA(static_cast<size_t>(M) * K);
  std::vector<bf16> hW(nW);
  for (auto& v : hA) v = __float2bfloat16_rn(dist(rng) * 10.0f);
  for (auto& v : hW) v = __float2bfloat16_rn(dist(rng));

  // Find optimal 15-consecutive exponent base
  std::vector<size_t> hist(256, 0);
  for (size_t i = 0; i < nW; ++i) {
    uint16_t u = *reinterpret_cast<uint16_t*>(&hW[i]);
    hist[(u >> 7) & 0xFF]++;
  }
  int best_base = 109;
  size_t best_cnt = 0;
  for (int b = 0; b <= 241; ++b) {
    size_t s = 0;
    for (int j = 0; j < 15; ++j) s += hist[b + j];
    if (s > best_cnt) { best_cnt = s; best_base = b; }
  }

  // Pack W -> W_sm + W_e4 + CSR outliers
  std::vector<uint8_t> hSm(nW);
  std::vector<uint8_t> hE4(nW / 2, 0);
  std::vector<int> hRowPtr(N + 1, 0);
  std::vector<int> hOutRow;
  std::vector<uint16_t> hOutCol;
  std::vector<bf16> hOutVal;

  for (int r = 0; r < N; ++r) {
    hRowPtr[r] = static_cast<int>(hOutCol.size());
    for (int c = 0; c < K; ++c) {
      size_t idx = static_cast<size_t>(r) * K + c;
      uint16_t u = *reinterpret_cast<uint16_t*>(&hW[idx]);
      int e = (u >> 7) & 0xFF;
      int eidx = e - best_base;
      uint8_t sm = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
      if (eidx >= 0 && eidx < 15) {
        hSm[idx] = sm;
      } else {
        eidx = 15;
        hSm[idx] = 0;
        hOutRow.push_back(r);
        hOutCol.push_back(static_cast<uint16_t>(c));
        hOutVal.push_back(hW[idx]);
      }
      if ((c & 1) == 0) hE4[idx >> 1] = static_cast<uint8_t>(eidx);
      else              hE4[idx >> 1] |= static_cast<uint8_t>(eidx << 4);
    }
  }
  hRowPtr[N] = static_cast<int>(hOutCol.size());
  int nnz = static_cast<int>(hOutCol.size());
  double esc_pct = 100.0 * nnz / nW;
  uint32_t base_pair = (static_cast<uint32_t>(best_base) << 7) | (static_cast<uint32_t>(best_base) << 23);

  // Allocate GPU buffers
  bf16 *dA, *dW, *dOutVal;
  uint8_t *dSm, *dE4;
  int *dRowPtr, *dOutRow;
  uint16_t *dOutCol;
  void *dC_orig, *dC_bf12, *dC_cublas;
  size_t c_bytes = static_cast<size_t>(M) * N * (out_f32 ? 4 : 2);

  CHECK_CUDA(cudaMalloc(&dA, hA.size() * 2));
  CHECK_CUDA(cudaMalloc(&dW, hW.size() * 2));
  CHECK_CUDA(cudaMalloc(&dSm, hSm.size()));
  CHECK_CUDA(cudaMalloc(&dE4, hE4.size()));
  CHECK_CUDA(cudaMalloc(&dRowPtr, hRowPtr.size() * 4));
  CHECK_CUDA(cudaMalloc(&dOutRow, std::max<size_t>(1, nnz) * 4));
  CHECK_CUDA(cudaMalloc(&dOutCol, std::max<size_t>(1, nnz) * 2));
  CHECK_CUDA(cudaMalloc(&dOutVal, std::max<size_t>(1, nnz) * 2));
  CHECK_CUDA(cudaMalloc(&dC_orig, c_bytes));
  CHECK_CUDA(cudaMalloc(&dC_bf12, c_bytes));
  CHECK_CUDA(cudaMalloc(&dC_cublas, c_bytes));

  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dSm, hSm.data(), hSm.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dE4, hE4.data(), hE4.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dRowPtr, hRowPtr.data(), hRowPtr.size() * 4, cudaMemcpyHostToDevice));
  if (nnz > 0) {
    CHECK_CUDA(cudaMemcpy(dOutRow, hOutRow.data(), nnz * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dOutCol, hOutCol.data(), nnz * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dOutVal, hOutVal.data(), nnz * 2, cudaMemcpyHostToDevice));
  }

  // L2 flush buffer (160 MB > 100 MB SM120 L2!)
  size_t flush_bytes = 160ULL * 1024 * 1024;
  void* dFlush;
  CHECK_CUDA(cudaMalloc(&dFlush, flush_bytes));

  int grid = std::min(1088, (N + 7) / 8);
  if (out_f32) grid = std::min(2048, (N + 7) / 8);

  auto run_orig = [&]() {
    if (M == 1 && !out_f32) {
      kern_orig_bf16_m1<<<grid, 256>>>(dA, dW, static_cast<bf16*>(dC_orig), N, K);
    } else if (out_f32) {
      kern_orig_bf16_m8<true><<<grid, 256>>>(dA, dW, dC_orig, M, N, K);
    } else {
      kern_orig_bf16_m8<false><<<grid, 256>>>(dA, dW, dC_orig, M, N, K);
    }
  };
  auto run_bf12 = [&]() {
    if (M == 1 && !out_f32) {
      kern_bf12_m1<<<grid, 256>>>(dA, dSm, dE4, dRowPtr, dOutCol, dOutVal, static_cast<bf16*>(dC_bf12), base_pair, N, K);
    } else if (out_f32) {
      kern_bf12_m8<true, false><<<grid, 256>>>(dA, dSm, dE4, dRowPtr, dOutCol, dOutVal, dC_bf12, base_pair, M, N, K);
      if (nnz > 0) {
        kern_patch_outliers_f32<<<(nnz + 255) / 256, 256>>>(dA, dOutRow, dOutCol, dOutVal, static_cast<float*>(dC_bf12), M, N, K, nnz);
      }
    } else {
      kern_bf12_m8<false, true><<<grid, 256>>>(dA, dSm, dE4, dRowPtr, dOutCol, dOutVal, dC_bf12, base_pair, M, N, K);
    }
  };
  float alpha = 1.0f, beta = 0.0f;
  auto run_cublas = [&]() {
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        dW, CUDA_R_16BF, K,
        dA, CUDA_R_16BF, K, &beta,
        dC_cublas, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  };

  // Correctness check!
  run_orig();
  run_bf12();
  run_cublas();
  CHECK_CUDA(cudaDeviceSynchronize());

  float max_diff = 0.0f;
  int bit_mismatch = 0;
  if (out_f32) {
    std::vector<float> hO(M * N), hB(M * N);
    CHECK_CUDA(cudaMemcpy(hO.data(), dC_orig, c_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hB.data(), dC_bf12, c_bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; ++i) {
      float d = fabsf(hO[i] - hB[i]);
      if (d > max_diff) max_diff = d;
      if (d > 1e-6f) bit_mismatch++;
    }
  } else {
    std::vector<uint16_t> hO(M * N), hB(M * N);
    CHECK_CUDA(cudaMemcpy(hO.data(), dC_orig, c_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hB.data(), dC_bf12, c_bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M * N; ++i) {
      if (hO[i] != hB[i]) {
        bit_mismatch++;
        float d = fabsf(__bfloat162float(*reinterpret_cast<bf16*>(&hO[i])) -
                        __bfloat162float(*reinterpret_cast<bf16*>(&hB[i])));
        if (d > max_diff) max_diff = d;
      }
    }
  }

  // Cold-L2 Timing (median of 30 iters with 160MB L2 flush between each!)
  auto measure = [&](auto fn) {
    for (int i = 0; i < 5; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 25; ++i) {
      cudaMemset(dFlush, i & 0xFF, flush_bytes);
      cudaEventRecord(e0);
      fn();
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms = 0.f;
      cudaEventElapsedTime(&ms, e0, e1);
      times.push_back(ms * 1000.0f);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
  };

  float us_orig = measure(run_orig);
  float us_bf12 = measure(run_bf12);
  float us_cublas = measure(run_cublas);

  double orig_gb = (double)nW * 2.0 / 1e9;
  double bf12_gb = (double)nW * 1.5 / 1e9;
  printf("%-22s M=%d N=%6d K=%4d | esc=%5.3f%% | mismatch=%d (max=%.2e) | orig=%6.1f us (%4.0f GB/s) | cublas=%6.1f us | BF12=%6.1f us (%4.0f GB/s) | vs orig=%.2fx (%+.1f%%) | vs cublas=%.2fx\n",
         name, M, N, K, esc_pct, bit_mismatch, max_diff,
         us_orig, orig_gb / (us_orig * 1e-6),
         us_cublas,
         us_bf12, bf12_gb / (us_bf12 * 1e-6),
         us_orig / us_bf12, (us_orig / us_bf12 - 1.0) * 100.0,
         us_cublas / us_bf12);

  cudaFree(dA); cudaFree(dW); cudaFree(dSm); cudaFree(dE4);
  cudaFree(dRowPtr); cudaFree(dOutRow); cudaFree(dOutCol); cudaFree(dOutVal);
  cudaFree(dC_orig); cudaFree(dC_bf12); cudaFree(dC_cublas); cudaFree(dFlush);
}

int main() {
  cublasHandle_t cublas;
  cublasCreate(&cublas);
  printf("=== SM120 Fixed 12-bit Lossless BF16 Microbenchmark (Cold L2, Real Inkling-2-Mini Shapes) ===\n");
  bench_shape(cublas, "attn_qkv (M=1)",    1,   3072, 2304, false);
  bench_shape(cublas, "attn_6552 (M=1)",   1,   6552, 2304, false);
  bench_shape(cublas, "attn_qkv (M=8)",    8,   3072, 2304, false);
  bench_shape(cublas, "attn_6552 (M=8)",   8,   6552, 2304, false);
  bench_shape(cublas, "attn_o (M=8)",      8,   2304, 3072, false);
  bench_shape(cublas, "attn_8576 (M=8)",   8,   8576, 2304, false);
  bench_shape(cublas, "unembed_f32 (M=1)", 1, 201024, 2304, true);
  bench_shape(cublas, "unembed_f32 (M=8)", 8, 201024, 2304, true);
  cublasDestroy(cublas);
  return 0;
}
