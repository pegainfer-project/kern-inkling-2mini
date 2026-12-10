// SPDX-License-Identifier: Apache-2.0
// SM120 (Blackwell) Target Verify Attention Kernels:
//   1. kern_attn_swa_verify_split: Split-KV sliding-window (W=1024) FP8 E4M3 attention
//      over states.seq_state ring + KCur/VCur for speculative verify (QLEN=8, H=24, HKV=8, D=128).
//      - Transposed MMA geometry: K @ Q^T [64x24] and V^T @ P^T [128x24] (100% Tensor Core util;
//        QLEN=10: 30 query rows padded to 32 = 4 n8 tiles, padded rows zero Q / zero Rel, never stored)
//      - Hardware ldmatrix.m8n8.x4 (FP8 K) + ldmatrix.m16n16.x2.trans.b8 (permuted-swizzled FP8 V)
//      - Direct coalesced Q register load (zero SMEM Q buffer, zero prologue sync)
//      - 3-buffer KV SMEM (k[2]+v[1]) + separate rel & p buffers (~32.7 KB -> 3 CTAs/SM on SM120!)
//      - Early PDL K0+V0 prefetch from SeqState BEFORE griddepcontrol.wait (overlaps attn_prologue!)
//      - Blackwell native 1-instr cvt.rn.bf16x2.e4m3x2 (F2FP.BF16.E4M3) + L2::256B prefetch
//      - Optional dedicated cur-only split (ring_splits < num_splits) to eliminate last-split straggler
//   2. kern_attn_full_verify_split: 2-phase (pure-bulk dist>=1024 + causal/Rel tail)
//      paged FP8 E4M3 full attention for speculative verify (QLEN=8, PAGE=64 == BN=64).
//      - 3 CTAs/SM (REG<=168, STACK:0, SMEM:33280 B), hardware ldmatrix K/V + direct-reg Q
//      - Proportional dynamic split-K across sequences (grid=[total_splits, 8, 1], total_splits=41/40)
//        eliminating uneven-KV stragglers at seqs=4/8 and filling all 320-328 SM slots at seqs=1..8;
//        seqs>8 take total_splits=4*seqs and a table recomputed from SeqLens (locate_split)
//      - Early PDL K0+V0 prefetch for bulk pages BEFORE griddepcontrol.wait (overlaps attn_prologue!)
//   3. kern_attn_verify_combine_dyn (4-warp float4 PDL dynamic split-KV combine + Gate + Sink)
//      and kern_attn_verify_combine_s{4,5,8,9,10,16,17,20,32,41} (1-warp float4 PDL combine, any QLEN).
//   Block-10 DSpark rounds (QLEN=10) use the *_q10 entries of 1-3 with the same parameters and grids;
//   the bodies live in rel_verify_{swa,full,combine_dyn}_body.cuh, included once per QLEN.

#include "fp8_bf16.cuh"
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

using bf16 = __nv_bfloat16;

namespace {

constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kGroup = 3;
constexpr int kHeadDim = 128;
constexpr int kRelExtent = 1024;
constexpr int kRing = 1024;
constexpr int kWindow = 1024;
constexpr int kBN = 64;             // keys per tile
constexpr int kThreads = 128;       // 4 warps
constexpr int kPRow = 72;           // 72 bf16 = 144 B = 36 banks (0 bank conflicts)

constexpr int64_t kSeqStateBytes = 90005376LL;
constexpr int64_t kSwaHeadRingBytes = 131072LL;   // 1024 * 128
constexpr int64_t kSwaHalfVisitBytes = 1048576LL; // 8 * 1024 * 128

constexpr int kPage = 64;                         // == kBN (1 tile == 1 full KV page!)
constexpr int64_t kKvPageBytes = 1179648LL;       // 9 * 2 * 8 * 64 * 128
constexpr int64_t kKvHalfPageBytes = 65536LL;     // 8 * 64 * 128
constexpr int64_t kKvHeadPageBytes = 8192LL;      // 64 * 128

// QLEN verify rows per seq -> QLEN * kGroup query rows per (seq, kv_head), padded up to whole MMA n8 tiles.
template <int QLEN, bool QSMEM = ((QLEN * kGroup + 7) / 8 > 5)>
struct VerifyRows {
  static constexpr int kQlen = QLEN;
  static constexpr int kRows = QLEN * kGroup;
  static constexpr int kTiles = (kRows + 7) / 8;
  static constexpr int kM = kTiles * 8;
  static constexpr bool kPadded = kM != kRows;
  static constexpr int kOutSteps = (kRows * (kHeadDim / 4) + kThreads - 1) / kThreads;
  // Q in shared memory: forced above 5 tiles (register-resident Q, 16 words per tile, spills); optional below to
  // fit 3 CTAs per SM.
  static constexpr bool kQSmem = QSMEM;
};

constexpr int kQPitch = kHeadDim + 8;  // bf16 per smem Q row (272 B: conflict-free 8 B fragment loads)

template <int QLEN>
__device__ __forceinline__ int seqs_of(int num_tokens) {
  return (QLEN == 8) ? (num_tokens >> 3) : (num_tokens / QLEN);
}

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kNegInf = -INFINITY;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_gmem) {
  uint32_t dst = smem_u32(dst_smem);
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(dst), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* dst_smem, const void* src_gmem, int src_size) {
  uint32_t dst = smem_u32(dst_smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src_gmem), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t x) {
  uint32_t res;
  res = kern_e4m3x2_to_bf16x2(x);
  return res;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t addr = smem_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_b8(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t addr = smem_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float lg2_approx(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float sigmoid_fast(float x) {
  return 1.0f / (1.0f + ex2_approx(-x * kLog2E));
}

__device__ __forceinline__ int swiz_c16(int row, int c16) {
  return c16 ^ (row & 7);
}

// Load 64x128 FP8 ring tile (K or V) from SeqState into dst[512] uint4 with 16B XOR swizzle.
template <bool PERM_V>
__device__ __forceinline__ void cp_async_ring_tile(
    uint4* __restrict__ dst,
    const uint8_t* __restrict__ ring_base,
    int k0,
    int past,
    int tid,
    bool full_valid) {
  (void)PERM_V;
  const int c16 = tid & 7;
  const int r0 = tid >> 3;
  const int col_byte = c16 << 4;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int r = r0 + step * 16;
    const int k = k0 + r;
    const int slot = k & (kRing - 1);
    const uint8_t* src = ring_base + static_cast<int64_t>(slot) * kHeadDim + col_byte;
    if (full_valid) {
      cp_async_cg_16(&dst[r * 8 + swiz_c16(r, c16)], src);
    } else {
      const int sz = (k >= 0 && k < past) ? 16 : 0;
      cp_async_cg_16_pred(&dst[r * 8 + swiz_c16(r, c16)], src, sz);
    }
  }
}

// Load 64x128 FP8 paged KV tile (K or V) from KVState into dst[512] uint4 with 16B XOR swizzle.
template <bool IS_V, bool PERM_V>
__device__ __forceinline__ void cp_async_page_tile(
    uint4* __restrict__ dst,
    const uint8_t* __restrict__ KVState,
    int kv_head,
    int page,
    int k0,
    int seqlen_k,
    int tid,
    bool full_valid) {
  (void)PERM_V;
  const int c16 = tid & 7;
  const int r0 = tid >> 3;
  const int col_byte = c16 << 4;
  const bool page_ok = (page >= 0);
  const int64_t safe_page = page_ok ? static_cast<int64_t>(page) : 0LL;
  const uint8_t* base = KVState
      + safe_page * kKvPageBytes
      + static_cast<int64_t>(kv_head) * kKvHeadPageBytes
      + (IS_V ? kKvHalfPageBytes : 0LL)
      + col_byte;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int r = r0 + step * 16;
    const uint8_t* src = base + static_cast<int64_t>(r) * kHeadDim;
    if (full_valid && page_ok) {
      cp_async_cg_16(&dst[r * 8 + swiz_c16(r, c16)], src);
    } else {
      const int sz = (page_ok && (k0 + r) < seqlen_k) ? 16 : 0;
      cp_async_cg_16_pred(&dst[r * 8 + swiz_c16(r, c16)], src, sz);
    }
  }
}

// Load Rel[q_start..q_start+QLEN-1, kv_head*3..+2, d_align..d_align+71] into dst[QLEN*3][72].
template <int QLEN>
__device__ __forceinline__ void cp_async_rel_tile(
    bf16 (&dst)[VerifyRows<QLEN>::kM][kPRow],
    const bf16* __restrict__ Rel,
    int q_start,
    int kv_head,
    int past,
    int k0,
    int tid,
    bool full_interior) {
#pragma unroll
  for (int idx = tid; idx < VerifyRows<QLEN>::kRows * 9; idx += kThreads) {
    const int m = idx / 9;
    const int chunk = idx - m * 9;
    const int tok = m / kGroup;
    const int head = kv_head * kGroup + (m - tok * kGroup);
    const int d_lo = (past + tok) - (k0 + kBN - 1);
    const int d_align = d_lo & ~7;
    const int d_c = d_align + (chunk << 3);
    const int64_t row_off = static_cast<int64_t>(q_start + tok) * (kHeads * kRelExtent)
                          + static_cast<int64_t>(head) * kRelExtent;
    if (full_interior) {
      if (chunk < 8 || (d_lo & 7) != 0) {
        cp_async_cg_16(&dst[m][chunk << 3], Rel + row_off + d_c);
      }
    } else {
      const bool ok = (static_cast<unsigned>(d_c) < static_cast<unsigned>(kRelExtent));
      const int safe_dc = ok ? d_c : 0;
      cp_async_cg_16_pred(&dst[m][chunk << 3], Rel + row_off + safe_dc, ok ? 16 : 0);
    }
  }
}

// Q^T B-fragments for the K @ Q^T MMAs, matching the ldmatrix_x4 K layout (d = ds*16 + tig*4..+3):
// register-resident (16 words per n8 tile) or read from a shared-memory copy of Q. Padded rows are zero.
template <int QLEN, bool SMEM>
struct QOperand;

template <int QLEN>
struct QOperand<QLEN, false> {
  using R = VerifyRows<QLEN>;
  uint32_t b0[8][R::kTiles];
  uint32_t b1[8][R::kTiles];

  __device__ __forceinline__ void load(const bf16* __restrict__ Q, int q_start, int kv_head, int gid, int tig,
                                       bf16 (*)[kQPitch], int) {
#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m = mt * 8 + gid;
      const int tok = m / kGroup;
      const int head = kv_head * kGroup + (m - tok * kGroup);
      const bf16* q_row = Q + (static_cast<int64_t>(q_start + tok) * kHeads + head) * kHeadDim;
      const bool real = !R::kPadded || m < R::kRows;
#pragma unroll
      for (int ds = 0; ds < 8; ++ds) {
        const uint2 qv = real ? *reinterpret_cast<const uint2*>(q_row + ds * 16 + tig * 4) : make_uint2(0u, 0u);
        b0[ds][mt] = qv.x;
        b1[ds][mt] = qv.y;
      }
    }
  }

  __device__ __forceinline__ uint2 operator()(int ds, int mt) const { return make_uint2(b0[ds][mt], b1[ds][mt]); }
};

template <int QLEN>
struct QOperand<QLEN, true> {
  using R = VerifyRows<QLEN>;
  const bf16 (*q)[kQPitch];
  int gid, tig;

  __device__ __forceinline__ void load(const bf16* __restrict__ Q, int q_start, int kv_head, int gid_, int tig_,
                                       bf16 (*q_s)[kQPitch], int tid) {
    for (int idx = tid; idx < R::kM * (kHeadDim / 8); idx += kThreads) {
      const int m = idx / (kHeadDim / 8);
      const int c = idx - m * (kHeadDim / 8);
      const int tok = m / kGroup;
      const int head = kv_head * kGroup + (m - tok * kGroup);
      const uint4 v = (!R::kPadded || m < R::kRows)
          ? *reinterpret_cast<const uint4*>(Q + (static_cast<int64_t>(q_start + tok) * kHeads + head) * kHeadDim + c * 8)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&q_s[m][c * 8]) = v;
    }
    __syncthreads();
    q = q_s;
    gid = gid_;
    tig = tig_;
  }

  __device__ __forceinline__ uint2 operator()(int ds, int mt) const {
    return *reinterpret_cast<const uint2*>(&q[mt * 8 + gid][ds * 16 + tig * 4]);
  }
};

// Compute S^T = K[64x128] @ Q^T[128xMT*8] for warp w (keys w*16..w*16+15) via 4 hardware ldmatrix_x4!
template <int MT, class QOp>
__device__ __forceinline__ void compute_kq_tile_ldm(
    float (&s)[MT][4],
    const uint4* __restrict__ smem_k,
    const QOp& qop,
    int w,
    int lane) {
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    s[mt][0] = 0.0f; s[mt][1] = 0.0f; s[mt][2] = 0.0f; s[mt][3] = 0.0f;
  }
  const int k_ld_row = w * 16 + ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c16_off = (lane >> 3) & 1;

#pragma unroll
  for (int ds2 = 0; ds2 < 4; ++ds2) {
    uint32_t b0, b1, b2, b3;
    ldmatrix_x4(b0, b1, b2, b3, &smem_k[k_ld_row * 8 + swiz_c16(k_ld_row, ds2 * 2 + k_ld_c16_off)]);
    const int ds_lo = ds2 * 2;
    const int ds_hi = ds_lo + 1;
    uint32_t a0 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b0));
    uint32_t a1 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b2));
    uint32_t a2 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b0 >> 16));
    uint32_t a3 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b2 >> 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint2 q = qop(ds_lo, mt);
      mma_m16n8k16_bf16(s[mt], a0, a1, a2, a3, q.x, q.y);
    }
    uint32_t c0 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b1));
    uint32_t c1 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b3));
    uint32_t c2 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b1 >> 16));
    uint32_t c3 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b3 >> 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint2 q = qop(ds_hi, mt);
      mma_m16n8k16_bf16(s[mt], c0, c1, c2, c3, q.x, q.y);
    }
  }
}

// Accumulate O^T += V^T[128xK] @ P^T[KxMT*8] for warp w (dims w*32..w*32+31) via hardware ldmatrix_x2_trans_b8!
template <int K_STEPS, int MT>
__device__ __forceinline__ void compute_vp_tile_ldm(
    float (&acc)[2][MT][4],
    const uint4* __restrict__ smem_v,
    const bf16 (&smem_p)[MT * 8][kPRow],
    int w,
    int lane,
    int gid,
    int tig) {
  const int v_dp = w * 2 + (lane >> 4);
  const int v_r_off = lane & 15;
#pragma unroll
  for (int ks = 0; ks < K_STEPS; ++ks) {
    const int k_base = ks * 16;
    const int vr = k_base + v_r_off;
    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x2_trans_b8(vb0, vb1, vb2, vb3, &smem_v[vr * 8 + swiz_c16(vr, v_dp)]);

    uint32_t b0[MT], b1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int m = mt * 8 + gid;
      // ldmatrix.m16n16.x2.trans.b8 returns contiguous keys {tig*4..tig*4+3} -> single 64-bit load!
      const uint2 pv = *reinterpret_cast<const uint2*>(&smem_p[m][k_base + tig * 4]);
      b0[mt] = pv.x;
      b1[mt] = pv.y;
    }

    uint32_t a0 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb0));
    uint32_t a1 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb1));
    uint32_t a2 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb0 >> 16));
    uint32_t a3 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb1 >> 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma_m16n8k16_bf16(acc[0][mt], a0, a1, a2, a3, b0[mt], b1[mt]);
    }

    uint32_t c0 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb2));
    uint32_t c1 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb3));
    uint32_t c2 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb2 >> 16));
    uint32_t c3 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb3 >> 16));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma_m16n8k16_bf16(acc[1][mt], c0, c1, c2, c3, b0[mt], b1[mt]);
    }
  }
}

__device__ __forceinline__ float col_reduce_max8(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

__device__ __forceinline__ float col_reduce_sum8(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  return v;
}

// Above 8 seqs the split table does not fit the 8-entry arrays below; it is recomputed from SeqLens instead.
// Seq r gets min(41, 1 + floor(spare * pages_r / sum_pages)) splits, in seq order; CTAs past the last one exit.
constexpr int kMaxSeqSplits = 41;

struct SplitBudget {
  int sum_pages;
  int spare;
};

struct SplitPlan {
  int req;
  int split;
  int num_splits;
  int n_pages;
};

__device__ __forceinline__ int seq_pages(const int32_t* __restrict__ SeqLens, int r) {
  const int sl = SeqLens[r];
  return (sl > 0) ? ((sl + kPage - 1) >> 6) : 0;
}

__device__ __forceinline__ SplitBudget split_budget(const int32_t* __restrict__ SeqLens, int seqs, int total_splits) {
  int sum_pages = 0;
  int active = 0;
  for (int r = 0; r < seqs; ++r) {
    const int p = seq_pages(SeqLens, r);
    sum_pages += p;
    active += (p > 0) ? 1 : 0;
  }
  return {sum_pages, total_splits - active};
}

__device__ __forceinline__ int seq_splits(int pages, SplitBudget b) {
  if (pages <= 0) return 0;
  const int extra = (b.spare > 0 && b.sum_pages > 0)
      ? static_cast<int>((static_cast<int64_t>(b.spare) * pages) / b.sum_pages) : 0;
  return min(1 + extra, kMaxSeqSplits);
}

__device__ __forceinline__ SplitPlan locate_split(
    const int32_t* __restrict__ SeqLens, int seqs, int total_splits, int gsplit) {
  const SplitBudget b = split_budget(SeqLens, seqs, total_splits);
  int rem = gsplit;
  for (int r = 0; r < seqs; ++r) {
    const int p = seq_pages(SeqLens, r);
    const int ns = seq_splits(p, b);
    if (rem < ns) return {r, rem, ns, p};
    rem -= ns;
  }
  return {-1, 0, 0, 0};
}

// Deterministic exact-integer proportional split allocation across seqs (1..8) into SMEM sh_sp[8], sh_np[8].
// Guarantees: sum(sh_sp) == total_splits (when any seq active), uniform seqs get exact floor/ceil equal splits,
// skewed seqs get splits strictly proportional to page counts (fixing uneven-KV SOL collapse!).
__device__ __forceinline__ void compute_dyn_splits_smem(
    const int32_t* __restrict__ SeqLens,
    int seqs,
    int total_splits,
    int* __restrict__ sh_sp,
    int* __restrict__ sh_np) {
  int sum_p = 0;
  int active = 0;
  for (int r = 0; r < seqs; ++r) {
    const int sl = SeqLens[r];
    const int pages = (sl > 0) ? ((sl + kPage - 1) >> 6) : 0;
    sh_np[r] = pages;
    sh_sp[r] = (pages > 0) ? 1 : 0;
    sum_p += pages;
    active += (pages > 0) ? 1 : 0;
  }
  const int rem_s = total_splits - active;
  if (rem_s > 0 && sum_p > 0) {
    int used = 0;
    for (int r = 0; r < seqs; ++r) {
      if (sh_np[r] > 0) {
        const int add = (rem_s * sh_np[r]) / sum_p;
        sh_sp[r] += add;
        used += add;
      }
    }
    int left = rem_s - used;
    while (left > 0) {
      int best = -1;
      for (int r = 0; r < seqs; ++r) {
        if (sh_np[r] <= 0) continue;
        if (best < 0 ||
            static_cast<int64_t>(sh_np[r]) * sh_sp[best] > static_cast<int64_t>(sh_np[best]) * sh_sp[r]) {
          best = r;
        }
      }
      if (best < 0) break;
      sh_sp[best] += 1;
      --left;
    }
  }
}

// QLEN=8: 32,256 B (+1 KB runtime = 33,280 B -> 3 CTAs/SM = 99,840 B <= 101,376 B on SM120!); QLEN=10: 34,816 B.
template <int M>
struct VerifySmem {
  alignas(16) uint4 k[2][kBN * 8];          // 16,384 B (k[2] + v reused for O epilogue staging, M <= 48 rows)
  alignas(16) uint4 v[kBN * 8];             //  8,192 B
  alignas(16) bf16 rel[M][kPRow];           //  M*144 B (separate from p so Rel_{it+1} prefetches with K_{it+1}!)
  alignas(16) bf16 p[M][kPRow];             //  M*144 B
  alignas(16) float m[4][M];                //  4-warp rowmax scratch; also holds dyn split table before loop
  alignas(16) float l[4][M];                //  4-warp rowsum scratch
};

// Padded rows of rel are never written by cp_async_rel_tile; zero them once so their scores stay finite.
template <int QLEN>
__device__ __forceinline__ void zero_pad_rel(bf16 (&rel)[VerifyRows<QLEN>::kM][kPRow], int tid) {
  using R = VerifyRows<QLEN>;
  if constexpr (R::kPadded) {
    constexpr int kChunks = (R::kM - R::kRows) * kPRow / 8;
    if (tid < kChunks) {
      reinterpret_cast<uint4*>(&rel[R::kRows][0])[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. SWA Verify Split-KV Attention Kernel (SM120, 3 CTAs/SM, PDL + ldmatrix)
// Grid: [num_splits, 8 (kv_heads), seqs], Block: [128, 1, 1]
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 3) kern_attn_swa_verify_split(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ SeqState,
    const uint8_t* __restrict__ KCur,
    const uint8_t* __restrict__ VCur,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ Lines,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    float sm_scale,
    float v_scale,
    int num_splits,
    int ring_splits) {
  using R = VerifyRows<8>;
#include "rel_verify_swa_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 2) kern_attn_swa_verify_split_q10(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ SeqState,
    const uint8_t* __restrict__ KCur,
    const uint8_t* __restrict__ VCur,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ Lines,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    float sm_scale,
    float v_scale,
    int num_splits,
    int ring_splits) {
  using R = VerifyRows<10>;
#include "rel_verify_swa_body.cuh"
}

// ---------------------------------------------------------------------------
// 2. Full Attention Verify Dynamic Split-KV Kernel (SM120, 3 CTAs/SM, PDL + ldmatrix)
// Grid: [total_splits, 8 (kv_heads), 1], Block: [128, 1, 1]
// Proportionally allocates total_splits (41 for seqs==1, 40 for seqs 2..8, 4*seqs above) across
// active sequences in proportion to page count (eliminating uneven-KV stragglers!).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(kThreads, 3) kern_attn_full_verify_split(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    int table_width,
    float sm_scale,
    float v_scale,
    int total_splits) {
  using R = VerifyRows<8>;
#include "rel_verify_full_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 3) kern_attn_full_verify_split_q10(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    int table_width,
    float sm_scale,
    float v_scale,
    int total_splits) {
  using R = VerifyRows<10>;
#include "rel_verify_full_body.cuh"
}

// ---------------------------------------------------------------------------
// 3. Fast 1-Warp 4-Way Pipelined Float4 Dynamic Split-KV Combine + Gate + Sink (SM120)
// Grid: [num_tokens, 24 (heads), 1], Block: [32, 1, 1]
// Issues up to 4 float4 OPart loads concurrently (4x MLP) while accumulating in
// exact serial split order (100% bit-identical to static combine!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void accum_active_splits_4x(
    float& o0, float& o1, float& o2, float& o3,
    uint32_t active_mask,
    float w_norm_lane,
    int s_base,
    const float* __restrict__ OPart,
    int64_t split_stride,
    int64_t base_row_head,
    int d4) {
  while (active_mask != 0u) {
    const int b0 = __ffs(active_mask) - 1;
    active_mask &= (active_mask - 1u);
    const float w0 = __shfl_sync(0xffffffffu, w_norm_lane, b0);
    const float4 v0 = *reinterpret_cast<const float4*>(
        OPart + (static_cast<int64_t>(s_base + b0) * split_stride + base_row_head) * kHeadDim + d4);
    if (active_mask != 0u) {
      const int b1 = __ffs(active_mask) - 1;
      active_mask &= (active_mask - 1u);
      const float w1 = __shfl_sync(0xffffffffu, w_norm_lane, b1);
      const float4 v1 = *reinterpret_cast<const float4*>(
          OPart + (static_cast<int64_t>(s_base + b1) * split_stride + base_row_head) * kHeadDim + d4);
      if (active_mask != 0u) {
        const int b2 = __ffs(active_mask) - 1;
        active_mask &= (active_mask - 1u);
        const float w2 = __shfl_sync(0xffffffffu, w_norm_lane, b2);
        const float4 v2 = *reinterpret_cast<const float4*>(
            OPart + (static_cast<int64_t>(s_base + b2) * split_stride + base_row_head) * kHeadDim + d4);
        if (active_mask != 0u) {
          const int b3 = __ffs(active_mask) - 1;
          active_mask &= (active_mask - 1u);
          const float w3 = __shfl_sync(0xffffffffu, w_norm_lane, b3);
          const float4 v3 = *reinterpret_cast<const float4*>(
              OPart + (static_cast<int64_t>(s_base + b3) * split_stride + base_row_head) * kHeadDim + d4);
          o0 = __fmaf_rn(w0, v0.x, o0); o1 = __fmaf_rn(w0, v0.y, o1); o2 = __fmaf_rn(w0, v0.z, o2); o3 = __fmaf_rn(w0, v0.w, o3);
          o0 = __fmaf_rn(w1, v1.x, o0); o1 = __fmaf_rn(w1, v1.y, o1); o2 = __fmaf_rn(w1, v1.z, o2); o3 = __fmaf_rn(w1, v1.w, o3);
          o0 = __fmaf_rn(w2, v2.x, o0); o1 = __fmaf_rn(w2, v2.y, o1); o2 = __fmaf_rn(w2, v2.z, o2); o3 = __fmaf_rn(w2, v2.w, o3);
          o0 = __fmaf_rn(w3, v3.x, o0); o1 = __fmaf_rn(w3, v3.y, o1); o2 = __fmaf_rn(w3, v3.z, o2); o3 = __fmaf_rn(w3, v3.w, o3);
          continue;
        }
        o0 = __fmaf_rn(w0, v0.x, o0); o1 = __fmaf_rn(w0, v0.y, o1); o2 = __fmaf_rn(w0, v0.z, o2); o3 = __fmaf_rn(w0, v0.w, o3);
        o0 = __fmaf_rn(w1, v1.x, o0); o1 = __fmaf_rn(w1, v1.y, o1); o2 = __fmaf_rn(w1, v1.z, o2); o3 = __fmaf_rn(w1, v1.w, o3);
        o0 = __fmaf_rn(w2, v2.x, o0); o1 = __fmaf_rn(w2, v2.y, o1); o2 = __fmaf_rn(w2, v2.z, o2); o3 = __fmaf_rn(w2, v2.w, o3);
        continue;
      }
      o0 = __fmaf_rn(w0, v0.x, o0); o1 = __fmaf_rn(w0, v0.y, o1); o2 = __fmaf_rn(w0, v0.z, o2); o3 = __fmaf_rn(w0, v0.w, o3);
      o0 = __fmaf_rn(w1, v1.x, o0); o1 = __fmaf_rn(w1, v1.y, o1); o2 = __fmaf_rn(w1, v1.z, o2); o3 = __fmaf_rn(w1, v1.w, o3);
      continue;
    }
    o0 = __fmaf_rn(w0, v0.x, o0); o1 = __fmaf_rn(w0, v0.y, o1); o2 = __fmaf_rn(w0, v0.z, o2); o3 = __fmaf_rn(w0, v0.w, o3);
  }
}

extern "C" __global__ void __launch_bounds__(32) kern_attn_verify_combine_dyn(
    const float* __restrict__ OPart,
    const float* __restrict__ LsePart,
    const bf16* __restrict__ Gate,
    const bf16* __restrict__ Sink,
    const int32_t* __restrict__ SeqLens,
    bf16* __restrict__ Y,
    int num_tokens,
    int stride_gate,
    int stride_sink,
    int total_splits) {
  using R = VerifyRows<8>;
#include "rel_verify_combine_dyn_body.cuh"
}

extern "C" __global__ void __launch_bounds__(32) kern_attn_verify_combine_dyn_q10(
    const float* __restrict__ OPart,
    const float* __restrict__ LsePart,
    const bf16* __restrict__ Gate,
    const bf16* __restrict__ Sink,
    const int32_t* __restrict__ SeqLens,
    bf16* __restrict__ Y,
    int num_tokens,
    int stride_gate,
    int stride_sink,
    int total_splits) {
  using R = VerifyRows<10>;
#include "rel_verify_combine_dyn_body.cuh"
}

// Block-12 / block-16 DSpark rounds (QLEN 12 / 16): 36 -> 40 / 48 query rows = 5 / 6 n8 tiles.

extern "C" __global__ void __launch_bounds__(kThreads, 2) kern_attn_swa_verify_split_q12(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ SeqState,
    const uint8_t* __restrict__ KCur,
    const uint8_t* __restrict__ VCur,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ Lines,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    float sm_scale,
    float v_scale,
    int num_splits,
    int ring_splits) {
  using R = VerifyRows<12>;
#include "rel_verify_swa_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 2) kern_attn_full_verify_split_q12(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    int table_width,
    float sm_scale,
    float v_scale,
    int total_splits) {
  using R = VerifyRows<12>;
#include "rel_verify_full_body.cuh"
}

extern "C" __global__ void __launch_bounds__(32) kern_attn_verify_combine_dyn_q12(
    const float* __restrict__ OPart,
    const float* __restrict__ LsePart,
    const bf16* __restrict__ Gate,
    const bf16* __restrict__ Sink,
    const int32_t* __restrict__ SeqLens,
    bf16* __restrict__ Y,
    int num_tokens,
    int stride_gate,
    int stride_sink,
    int total_splits) {
  using R = VerifyRows<12>;
#include "rel_verify_combine_dyn_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 2) kern_attn_swa_verify_split_q16(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ SeqState,
    const uint8_t* __restrict__ KCur,
    const uint8_t* __restrict__ VCur,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ Lines,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    float sm_scale,
    float v_scale,
    int num_splits,
    int ring_splits) {
  using R = VerifyRows<16>;
#include "rel_verify_swa_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 2) kern_attn_full_verify_split_q16(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    int table_width,
    float sm_scale,
    float v_scale,
    int total_splits) {
  using R = VerifyRows<16>;
#include "rel_verify_full_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 3) kern_attn_full_verify_split_q12_o3(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    int table_width,
    float sm_scale,
    float v_scale,
    int total_splits) {
  using R = VerifyRows<12, true>;  // Q in shared memory: 3 CTAs per SM (seqs >= 2)
#include "rel_verify_full_body.cuh"
}

extern "C" __global__ void __launch_bounds__(kThreads, 3) kern_attn_full_verify_split_q16_o3(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    int table_width,
    float sm_scale,
    float v_scale,
    int total_splits) {
  using R = VerifyRows<16, true>;  // Q in shared memory: 3 CTAs per SM (seqs >= 2)
#include "rel_verify_full_body.cuh"
}

extern "C" __global__ void __launch_bounds__(32) kern_attn_verify_combine_dyn_q16(
    const float* __restrict__ OPart,
    const float* __restrict__ LsePart,
    const bf16* __restrict__ Gate,
    const bf16* __restrict__ Sink,
    const int32_t* __restrict__ SeqLens,
    bf16* __restrict__ Y,
    int num_tokens,
    int stride_gate,
    int stride_sink,
    int total_splits) {
  using R = VerifyRows<16>;
#include "rel_verify_combine_dyn_body.cuh"
}

#include "rel_verify_q16_2wg.cuh"

extern "C" __global__ void __launch_bounds__(kThreads2wg, 2) kern_attn_swa_verify_split_q16_2wg(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ SeqState,
    const uint8_t* __restrict__ KCur,
    const uint8_t* __restrict__ VCur,
    const bf16* __restrict__ Rel,
    const int32_t* __restrict__ Lines,
    const int32_t* __restrict__ SeqLens,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    int num_tokens,
    float sm_scale,
    float v_scale,
    int num_splits,
    int ring_splits) {
  rel_verify_swa_q16_2wg_impl(
      Q, SeqState, KCur, VCur, Rel, Lines, SeqLens, OPart, LsePart,
      num_tokens, sm_scale, v_scale, num_splits, ring_splits);
}

// ---------------------------------------------------------------------------
// 4. Fast 1-Warp Float4 Static Split-KV Combine + Gate + Sink Epilogue (SM120)
// Grid: [num_tokens, 24 (heads), 1], Block: [32, 1, 1]
// ---------------------------------------------------------------------------
template <int NUM_SPLITS>
__device__ __forceinline__ void attn_verify_combine_impl(
    const float* __restrict__ OPart,
    const float* __restrict__ LsePart,
    const bf16* __restrict__ Gate,
    const bf16* __restrict__ Sink,
    bf16* __restrict__ Y,
    int num_tokens,
    int stride_gate,
    int stride_sink) {
  const int64_t row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int d4 = lane << 2;

  const uint2 gate_raw = *reinterpret_cast<const uint2*>(
      Gate + row * stride_gate + head * kHeadDim + d4);
  const bf16* g_bf = reinterpret_cast<const bf16*>(&gate_raw);
  const float g0 = __bfloat162float(g_bf[0]);
  const float g1 = __bfloat162float(g_bf[1]);
  const float g2 = __bfloat162float(g_bf[2]);
  const float g3 = __bfloat162float(g_bf[3]);
  const float sink_val = __bfloat162float(Sink[row * stride_sink + head]);

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int64_t base_row_head = row * kHeads + head;
  const int64_t split_stride = static_cast<int64_t>(num_tokens) * kHeads;

  float lse_s = (lane < NUM_SPLITS) ? LsePart[static_cast<int64_t>(lane) * split_stride + base_row_head] : kNegInf;
  float lse_s1 = kNegInf;
  float lse_max = lse_s;
  if constexpr (NUM_SPLITS > 32) {
    lse_s1 = ((lane + 32) < NUM_SPLITS)
        ? LsePart[static_cast<int64_t>(lane + 32) * split_stride + base_row_head]
        : kNegInf;
    lse_max = fmaxf(lse_s, lse_s1);
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, off));
  }

  bf16* dst = Y + row * (kHeads * kHeadDim) + head * kHeadDim + d4;
  if (lse_max == kNegInf) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    return;
  }

  float w_lane = (lane < NUM_SPLITS) ? ex2_approx(lse_s - lse_max) : 0.0f;
  float w_lane1 = 0.0f;
  float w_sum = w_lane;
  if constexpr (NUM_SPLITS > 32) {
    w_lane1 = ((lane + 32) < NUM_SPLITS) ? ex2_approx(lse_s1 - lse_max) : 0.0f;
    w_sum = w_lane + w_lane1;
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
  }

  if (w_sum == 0.0f) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    return;
  }

  const float inv_w_sum = 1.0f / w_sum;
  const float w_norm_lane = w_lane * inv_w_sum;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  accum_active_splits_4x(
      o0, o1, o2, o3, __ballot_sync(0xffffffffu, w_lane > 0.0f),
      w_norm_lane, 0, OPart, split_stride, base_row_head, d4);
  if constexpr (NUM_SPLITS > 32) {
    const float w_norm_lane1 = w_lane1 * inv_w_sum;
    accum_active_splits_4x(
        o0, o1, o2, o3, __ballot_sync(0xffffffffu, w_lane1 > 0.0f),
        w_norm_lane1, 32, OPart, split_stride, base_row_head, d4);
  }

  const float lse_nat = (lg2_approx(w_sum) + lse_max) * kLn2;
  const float sink_scale = sigmoid_fast(lse_nat - sink_val);

  uint2 out_raw;
  bf16* out_bf = reinterpret_cast<bf16*>(&out_raw);
  out_bf[0] = __float2bfloat16_rn(o0 * sigmoid_fast(g0) * sink_scale);
  out_bf[1] = __float2bfloat16_rn(o1 * sigmoid_fast(g1) * sink_scale);
  out_bf[2] = __float2bfloat16_rn(o2 * sigmoid_fast(g2) * sink_scale);
  out_bf[3] = __float2bfloat16_rn(o3 * sigmoid_fast(g3) * sink_scale);
  *reinterpret_cast<uint2*>(dst) = out_raw;
}

#define DEFINE_COMBINE(S) \
  extern "C" __global__ void __launch_bounds__(32) kern_attn_verify_combine_s##S( \
      const float* __restrict__ OPart, const float* __restrict__ LsePart, \
      const bf16* __restrict__ Gate, const bf16* __restrict__ Sink, bf16* __restrict__ Y, \
      int num_tokens, int stride_gate, int stride_sink) { \
    attn_verify_combine_impl<S>(OPart, LsePart, Gate, Sink, Y, num_tokens, stride_gate, stride_sink); \
  }

DEFINE_COMBINE(4)
DEFINE_COMBINE(5)
DEFINE_COMBINE(8)
DEFINE_COMBINE(9)
DEFINE_COMBINE(10)
DEFINE_COMBINE(16)
DEFINE_COMBINE(17)
DEFINE_COMBINE(20)
DEFINE_COMBINE(32)
DEFINE_COMBINE(41)
#undef DEFINE_COMBINE
