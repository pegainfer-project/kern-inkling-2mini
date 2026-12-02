// SPDX-License-Identifier: Apache-2.0
// SM100-family full-attention prefill bulk for Inkling-2-Mini.
//
// Same math, same MMA operands and same accumulation order as
// kern_rel_full_prefill_bulk_bf16_m128_sm120. SM100 has no one-instruction
// E4M3 -> BF16 cvt (four instructions per pair), and the SM120 kernel has every
// warp convert the whole K/V page for itself. Here each page is converted once
// per CTA: the warps split the page's 32 fragment groups, write the converted
// operand registers to shared memory in lane order, and every warp then reads
// the registers it would have produced.

#include "rel_attn_sm120.cu"
#include "fmha_sm103/bulk_contract.cuh"

namespace {

constexpr int kFragGroups = 16;                    // per K and per V: 16 x (2 x uint4 per lane)
constexpr int kFragBytes = kFragGroups * 2 * 32 * 16;  // 16 KB
constexpr int kFp8StageBytes = 16384;

template <int NUM_WARPS>
__device__ __forceinline__ void produce_fragments(
    const uint4* __restrict__ k_swiz,
    const uint4* __restrict__ v_swiz,
    uint4* __restrict__ frag_k,
    uint4* __restrict__ frag_v,
    int warp,
    int lane) {
  const int k_ld_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c16_off = (lane >> 3) & 1;
#pragma unroll
  for (int g = warp; g < kFragGroups; g += NUM_WARPS) {
    const int np = g >> 2;
    const int ks2 = g & 3;
    const int r = np * 16 + k_ld_row_off;
    const int c16_base = ks2 * 2 + k_ld_c16_off;
    uint32_t b0, b1, b2, b3;
    ldmatrix_x4(b0, b1, b2, b3, &k_swiz[r * 8 + swizzle_fp8_c16(r, c16_base)]);
    frag_k[(g * 2 + 0) * 32 + lane] = make_uint4(
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b0)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b0 >> 16)),
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b2)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b2 >> 16)));
    frag_k[(g * 2 + 1) * 32 + lane] = make_uint4(
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b1)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b1 >> 16)),
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b3)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(b3 >> 16)));
  }
#pragma unroll
  for (int h = warp; h < kFragGroups; h += NUM_WARPS) {
    const int dp = h >> 1;
    const int half = h & 1;
    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x2_trans_b8(vb0, vb1, vb2, vb3, &v_swiz[(half * 32 + lane) * 8 + swizzle_fp8_c16(lane, dp)]);
    frag_v[(h * 2 + 0) * 32 + lane] = make_uint4(
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb0)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb0 >> 16)),
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb1)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb1 >> 16)));
    frag_v[(h * 2 + 1) * 32 + lane] = make_uint4(
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb2)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb2 >> 16)),
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb3)), cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(vb3 >> 16)));
  }
}

template <int NUM_WARPS, int STAGES>
__device__ __forceinline__ void run_full_prefill_bulk_shared_cvt(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KVState,
    const int* __restrict__ BlockTable,
    const int* __restrict__ SeqLens,
    float* __restrict__ OBulk,
    float* __restrict__ LseBulk,
    int num_tokens,
    float sm_scale) {
  constexpr int THREADS = NUM_WARPS * 32;
  constexpr int BLOCK_M = NUM_WARPS * 16;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tig = lane & 3;

  const int block_m0 = blockIdx.x * BLOCK_M;
  if (block_m0 >= num_tokens) return;
  const int head = blockIdx.y;
  const int kv_head = head / kGroup;

  const int seqlen_k = SeqLens[0];
  const int past = seqlen_k - num_tokens;
  const int aligned_tok = (block_m0 / kBulkAlign) * kBulkAlign;
  const int aligned_pos_lo = past + aligned_tok;
  const int n_bulk_pages = min(max(aligned_pos_lo - kRelExtent + 1, 0) / kPage, seqlen_k / kPage);
  if (n_bulk_pages <= 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }

  const int m0 = block_m0 + warp * 16;
  const int r0 = m0 + gid;
  const int r1 = m0 + gid + 8;
  const bool valid0 = (r0 < num_tokens);
  const bool valid1 = (r1 < num_tokens);

  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint32_t q_reg[8][4];
  const bf16* q_row0 = valid0 ? (Q + static_cast<int64_t>(r0) * (kHeads * kHeadDim) + head * kHeadDim) : nullptr;
  const bf16* q_row1 = valid1 ? (Q + static_cast<int64_t>(r1) * (kHeads * kHeadDim) + head * kHeadDim) : nullptr;
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int d_base = ks * 16 + tig * 4;
    uint2 qv0 = valid0 ? *reinterpret_cast<const uint2*>(q_row0 + d_base) : make_uint2(0u, 0u);
    uint2 qv1 = valid1 ? *reinterpret_cast<const uint2*>(q_row1 + d_base) : make_uint2(0u, 0u);
    q_reg[ks][0] = qv0.x;
    q_reg[ks][1] = qv1.x;
    q_reg[ks][2] = qv0.y;
    q_reg[ks][3] = qv1.y;
  }

  extern __shared__ __align__(16) uint8_t smem[];
  uint4* frag_k = reinterpret_cast<uint4*>(smem + STAGES * kFp8StageBytes);
  uint4* frag_v = reinterpret_cast<uint4*>(smem + STAGES * kFp8StageBytes + kFragBytes);
  const uint8_t* kv_head_ptr = KVState + static_cast<int64_t>(kv_head) * kStrideKvHead;

  const int prime = min(STAGES - 1, n_bulk_pages);
  for (int p = 0; p < prime; ++p) {
    const int page = max(BlockTable[p], 0);
    const uint8_t* k_base = kv_head_ptr + static_cast<int64_t>(page) * kStrideKvBlk;
    load_paged_kv_swizzled_bf16<THREADS>(
        reinterpret_cast<uint4*>(smem + p * kFp8StageBytes),
        reinterpret_cast<uint4*>(smem + p * kFp8StageBytes + 8192),
        k_base, k_base + kStrideKvHalf, tid);
    cp_async_commit();
  }

  float acc[16][4];
#pragma unroll
  for (int di = 0; di < 16; ++di) {
    acc[di][0] = 0.0f;
    acc[di][1] = 0.0f;
    acc[di][2] = 0.0f;
    acc[di][3] = 0.0f;
  }
  float m_i0 = -INFINITY;
  float m_i1 = -INFINITY;
  float l_i0 = 0.0f;
  float l_i1 = 0.0f;
  const float qk_scale = sm_scale * kLog2E;

  int stage = 0;
  int next_issue = prime;
  for (int n = 0; n < n_bulk_pages; ++n) {
    if (next_issue < n_bulk_pages) {
      const int issue_stage = (stage + STAGES - 1) % STAGES;
      const int page = max(BlockTable[next_issue], 0);
      const uint8_t* k_base = kv_head_ptr + static_cast<int64_t>(page) * kStrideKvBlk;
      load_paged_kv_swizzled_bf16<THREADS>(
          reinterpret_cast<uint4*>(smem + issue_stage * kFp8StageBytes),
          reinterpret_cast<uint4*>(smem + issue_stage * kFp8StageBytes + 8192),
          k_base, k_base + kStrideKvHalf, tid);
      cp_async_commit();
      ++next_issue;
      cp_async_wait<STAGES - 1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    produce_fragments<NUM_WARPS>(
        reinterpret_cast<const uint4*>(smem + stage * kFp8StageBytes),
        reinterpret_cast<const uint4*>(smem + stage * kFp8StageBytes + 8192),
        frag_k, frag_v, warp, lane);
    __syncthreads();

    float s[8][4];
    float row_max0 = m_i0;
    float row_max1 = m_i1;
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
      float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
      for (int ks2 = 0; ks2 < 4; ++ks2) {
        const int g = np * 4 + ks2;
        const uint4 lo = frag_k[(g * 2 + 0) * 32 + lane];
        const uint4 hi = frag_k[(g * 2 + 1) * 32 + lane];
        const int ks_lo = ks2 * 2;
        const int ks_hi = ks_lo + 1;
        mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3,
                          q_reg[ks_lo][0], q_reg[ks_lo][1], q_reg[ks_lo][2], q_reg[ks_lo][3], lo.x, lo.y);
        mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3,
                          q_reg[ks_lo][0], q_reg[ks_lo][1], q_reg[ks_lo][2], q_reg[ks_lo][3], lo.z, lo.w);
        mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3,
                          q_reg[ks_hi][0], q_reg[ks_hi][1], q_reg[ks_hi][2], q_reg[ks_hi][3], hi.x, hi.y);
        mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3,
                          q_reg[ks_hi][0], q_reg[ks_hi][1], q_reg[ks_hi][2], q_reg[ks_hi][3], hi.z, hi.w);
      }
      s[np * 2][0] = s0_0 * qk_scale;
      s[np * 2][1] = s0_1 * qk_scale;
      s[np * 2][2] = s0_2 * qk_scale;
      s[np * 2][3] = s0_3 * qk_scale;
      s[np * 2 + 1][0] = s1_0 * qk_scale;
      s[np * 2 + 1][1] = s1_1 * qk_scale;
      s[np * 2 + 1][2] = s1_2 * qk_scale;
      s[np * 2 + 1][3] = s1_3 * qk_scale;
      row_max0 = fmaxf(row_max0, fmaxf(fmaxf(s[np * 2][0], s[np * 2][1]), fmaxf(s[np * 2 + 1][0], s[np * 2 + 1][1])));
      row_max1 = fmaxf(row_max1, fmaxf(fmaxf(s[np * 2][2], s[np * 2][3]), fmaxf(s[np * 2 + 1][2], s[np * 2 + 1][3])));
    }

    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

    const float alpha0 = ex2_approx(m_i0 - row_max0);
    const float alpha1 = ex2_approx(m_i1 - row_max1);
    m_i0 = row_max0;
    m_i1 = row_max1;

    uint32_t pa[4][4];
    float psum0 = 0.0f;
    float psum1 = 0.0f;
#pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
      const float p00 = ex2_approx(s[kp * 2][0] - row_max0);
      const float p01 = ex2_approx(s[kp * 2][1] - row_max0);
      const float p02 = ex2_approx(s[kp * 2][2] - row_max1);
      const float p03 = ex2_approx(s[kp * 2][3] - row_max1);
      const float p10 = ex2_approx(s[kp * 2 + 1][0] - row_max0);
      const float p11 = ex2_approx(s[kp * 2 + 1][1] - row_max0);
      const float p12 = ex2_approx(s[kp * 2 + 1][2] - row_max1);
      const float p13 = ex2_approx(s[kp * 2 + 1][3] - row_max1);
      psum0 += (p00 + p01) + (p10 + p11);
      psum1 += (p02 + p03) + (p12 + p13);
      pa[kp][0] = pack_f32x2_to_bf16x2(p00, p01);
      pa[kp][1] = pack_f32x2_to_bf16x2(p02, p03);
      pa[kp][2] = pack_f32x2_to_bf16x2(p10, p11);
      pa[kp][3] = pack_f32x2_to_bf16x2(p12, p13);
    }
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
    l_i0 = __fmaf_rn(l_i0, alpha0, psum0);
    l_i1 = __fmaf_rn(l_i1, alpha1, psum1);

#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      acc[dp * 2][0] = __fmul_rn(acc[dp * 2][0], alpha0);
      acc[dp * 2][1] = __fmul_rn(acc[dp * 2][1], alpha0);
      acc[dp * 2][2] = __fmul_rn(acc[dp * 2][2], alpha1);
      acc[dp * 2][3] = __fmul_rn(acc[dp * 2][3], alpha1);
      acc[dp * 2 + 1][0] = __fmul_rn(acc[dp * 2 + 1][0], alpha0);
      acc[dp * 2 + 1][1] = __fmul_rn(acc[dp * 2 + 1][1], alpha0);
      acc[dp * 2 + 1][2] = __fmul_rn(acc[dp * 2 + 1][2], alpha1);
      acc[dp * 2 + 1][3] = __fmul_rn(acc[dp * 2 + 1][3], alpha1);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int h = dp * 2 + half;
        const uint4 v01 = frag_v[(h * 2 + 0) * 32 + lane];
        const uint4 v23 = frag_v[(h * 2 + 1) * 32 + lane];
        const uint32_t* pa_lo = pa[half * 2];
        const uint32_t* pa_hi = pa[half * 2 + 1];
        mma_m16n8k16_bf16(acc[dp * 2][0], acc[dp * 2][1], acc[dp * 2][2], acc[dp * 2][3],
                          pa_lo[0], pa_lo[1], pa_lo[2], pa_lo[3], v01.x, v01.y);
        mma_m16n8k16_bf16(acc[dp * 2 + 1][0], acc[dp * 2 + 1][1], acc[dp * 2 + 1][2], acc[dp * 2 + 1][3],
                          pa_lo[0], pa_lo[1], pa_lo[2], pa_lo[3], v01.z, v01.w);
        mma_m16n8k16_bf16(acc[dp * 2][0], acc[dp * 2][1], acc[dp * 2][2], acc[dp * 2][3],
                          pa_hi[0], pa_hi[1], pa_hi[2], pa_hi[3], v23.x, v23.y);
        mma_m16n8k16_bf16(acc[dp * 2 + 1][0], acc[dp * 2 + 1][1], acc[dp * 2 + 1][2], acc[dp * 2 + 1][3],
                          pa_hi[0], pa_hi[1], pa_hi[2], pa_hi[3], v23.z, v23.w);
      }
    }
    stage = (stage + 1 == STAGES) ? 0 : (stage + 1);
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const bool empty0 = (l_i0 == 0.0f);
  const bool empty1 = (l_i1 == 0.0f);
  const float inv_l0 = empty0 ? 0.0f : __fdividef(1.0f, l_i0);
  const float inv_l1 = empty1 ? 0.0f : __fdividef(1.0f, l_i1);
  const float lse0 = empty0 ? -INFINITY : (m_i0 + log2f(l_i0));
  const float lse1 = empty1 ? -INFINITY : (m_i1 + log2f(l_i1));

  if (valid0) {
    if (tig == 0) LseBulk[static_cast<int64_t>(r0) * kHeads + head] = lse0;
    float* dst0 = OBulk + (static_cast<int64_t>(r0) * kHeads + head) * kHeadDim;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
      const int d = di * 8 + tig * 2;
      *reinterpret_cast<float2*>(dst0 + d) = make_float2(acc[di][0] * inv_l0, acc[di][1] * inv_l0);
    }
  }
  if (valid1) {
    if (tig == 0) LseBulk[static_cast<int64_t>(r1) * kHeads + head] = lse1;
    float* dst1 = OBulk + (static_cast<int64_t>(r1) * kHeads + head) * kHeadDim;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
      const int d = di * 8 + tig * 2;
      *reinterpret_cast<float2*>(dst1 + d) = make_float2(acc[di][2] * inv_l1, acc[di][3] * inv_l1);
    }
  }
}

}  // namespace

#define KERN_FULL_BULK_SM103(NAME, WARPS, STAGES, MIN_BLOCKS)                                       \
  extern "C" __global__ void __launch_bounds__((WARPS) * 32, MIN_BLOCKS) NAME(                      \
      const bf16* __restrict__ Q, const uint8_t* __restrict__ KVState,                               \
      const int* __restrict__ BlockTable, const int* __restrict__ SeqLens,                           \
      float* __restrict__ OBulk, float* __restrict__ LseBulk, int num_tokens, int table_width,       \
      float sm_scale) {                                                                              \
    (void)table_width;                                                                               \
    run_full_prefill_bulk_shared_cvt<WARPS, STAGES>(                                                 \
        Q, KVState, BlockTable, SeqLens, OBulk, LseBulk, num_tokens, sm_scale);                      \
  }

KERN_FULL_BULK_SM103(kern_rel_full_bulk_m128_s3_sm103, 8, 3, 1)
KERN_FULL_BULK_SM103(kern_rel_full_bulk_m128_s4_sm103, 8, 4, 1)
KERN_FULL_BULK_SM103(kern_rel_full_bulk_m128_s3_2cta_sm103, 8, 3, 2)
KERN_FULL_BULK_SM103(kern_rel_full_bulk_m64_s3_sm103, 4, 3, 2)

// The chunks bulk_attn_sm103 skips: bulk keys beyond its dense scratch (kmax > max_keys).
extern "C" __global__ void __launch_bounds__(256, 1) kern_rel_full_bulk_m128_s3_over_sm103(
    const bf16* __restrict__ Q, const uint8_t* __restrict__ KVState, const int* __restrict__ BlockTable,
    const int* __restrict__ SeqLens, float* __restrict__ OBulk, float* __restrict__ LseBulk, int num_tokens,
    int max_keys, float sm_scale) {
  const int seqlen_k = SeqLens[0];
  if (bulk::bulk_keys(num_tokens - 1, seqlen_k - num_tokens, seqlen_k) <= max_keys) return;
  run_full_prefill_bulk_shared_cvt<8, 3>(Q, KVState, BlockTable, SeqLens, OBulk, LseBulk, num_tokens, sm_scale);
}
