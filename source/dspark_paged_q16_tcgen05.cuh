// SPDX-License-Identifier: Apache-2.0
// SM103 (Blackwell) tcgen05 UMMA FP16 paged split-KV attention for DSpark layer 1 (QLEN=16, 2 CTAs/SM).
// Dynamic SMEM: 81,920 B (sQ 16KB + 2x sK 32KB + 2x sV 32KB) + 256 TMEM cols.
// Processes FP8 prefix pages (0..tile_count-1) and the live BF16 draft block (tile_count, bidirectional)
// in one uniform tcgen05 pipeline, applying v_scale to prefix O inside the live tile's TMEM rescale step.

#pragma once

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)

#include <cuda_fp16.h>

namespace {

constexpr int kDsTcAllocCols = 256;
constexpr int kDsTcOffQ = 0;
constexpr int kDsTcOffK = 16384;
constexpr int kDsTcOffV = 49152;  // total = 81,920 B (2 CTAs/SM)

__device__ __forceinline__ uint32_t ds_tc_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t ds_tc_desc_kmaj(uint32_t a) {
  return (0x40004040ULL << 32) | uint64_t(0x00010000u | ((a >> 4) & 0x3FFFu));
}

__device__ __forceinline__ uint64_t ds_tc_desc_mnmaj(uint32_t a, uint32_t lbo) {
  return (0x40004040ULL << 32) | uint64_t(((lbo >> 4) << 16) | ((a >> 4) & 0x3FFFu));
}

__device__ __forceinline__ constexpr uint32_t ds_tc_idesc_f16(int M, int N, int am, int bm) {
  return (1u << 4) | (uint32_t(am) << 15) | (uint32_t(bm) << 16)
      | (uint32_t(N >> 3) << 17) | (uint32_t(M >> 4) << 24);
}

__device__ __forceinline__ uint32_t ds_tc_e4m3x2_f16x2(uint16_t raw) {
  uint32_t o;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(o) : "h"(raw));
  return o;
}

__device__ __forceinline__ uint32_t ds_tc_bf16x2_f16x2(uint32_t b) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
  const __half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 ds_tc_bf16x8_f16x8(uint4 v) {
  return make_uint4(
      ds_tc_bf16x2_f16x2(v.x), ds_tc_bf16x2_f16x2(v.y),
      ds_tc_bf16x2_f16x2(v.z), ds_tc_bf16x2_f16x2(v.w));
}

__device__ __forceinline__ uint4 ds_tc_ld_gmem_v4(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ void ds_tc_mbar_init(uint64_t* m, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(ds_tc_smem_u32(m)), "r"(count));
}

__device__ __forceinline__ void ds_tc_mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(ds_tc_smem_u32(m)) : "memory");
}

__device__ __forceinline__ void ds_tc_mbar_wait(uint64_t* m, int phase) {
  const uint32_t addr = ds_tc_smem_u32(m);
  asm volatile(
      "{\n\t.reg .pred p;\n\tL_DS_MB:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra L_DS_MB;\n\t}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void ds_tc_warp_wait(uint64_t* m, int phase, int lane) {
  if (lane == 0) ds_tc_mbar_wait(m, phase);
  __syncwarp();
}

__device__ __forceinline__ void ds_tc_warp_arrive(uint64_t* m, int lane) {
  __syncwarp();
  if (lane == 0) ds_tc_mbar_arrive(m);
}

__device__ __forceinline__ void ds_tc_commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
               :: "r"(ds_tc_smem_u32(m)) : "memory");
}

__device__ __forceinline__ void ds_tc_umma_ss(uint32_t tc, uint64_t da, uint64_t db, uint32_t id, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
      :: "r"(tc), "l"(da), "l"(db), "r"(id), "r"(acc) : "memory");
}

__device__ __forceinline__ void ds_tc_umma_ts(uint32_t tc, uint32_t ta, uint64_t db, uint32_t id, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
      :: "r"(tc), "r"(ta), "l"(db), "r"(id), "r"(acc) : "memory");
}

__device__ __forceinline__ void ds_tc_tmem_ld(uint32_t addr, uint32_t (&r)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
        "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(addr));
  asm volatile("tcgen05.wait::ld.sync.aligned;");
}

__device__ __forceinline__ void ds_tc_tmem_st_f32(uint32_t addr, const uint32_t (&r)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x256b.x8.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
      "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
      :: "r"(addr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
         "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
         "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
         "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;");
}

__device__ __forceinline__ void ds_tc_tmem_st_f16(uint32_t addr, const uint32_t (&r)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x128b.x8.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
      :: "r"(addr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
         "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;");
}

__device__ __forceinline__ void ds_tc_load_fp8_v4(
    uint4 (&raw)[4], const uint8_t* __restrict__ page_base, int64_t slot_stride,
    int k0, int prefix, int rb, int cb, bool full_valid) {
  const uint8_t* base = page_base + cb;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r = rb + (s << 4);
    const bool ok = full_valid || ((k0 + r) < prefix);
    raw[s] = ok ? ds_tc_ld_gmem_v4(base + static_cast<int64_t>(r) * slot_stride) : make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void ds_tc_cvt_store_v4(
    uint8_t* __restrict__ dst_base, const uint4 (&raw)[4], int rb, int c_fp8) {
  uint8_t* dst = dst_base + (c_fp8 >> 2) * 8192;
  const int c16_lo = (c_fp8 & 3) << 1;
  const int c16_hi = c16_lo + 1;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r = rb + (s << 4);
    const int r7 = r & 7;
    const uint4 v = raw[s];
    *reinterpret_cast<uint4*>(dst + (r << 7) + ((c16_lo ^ r7) << 4)) = make_uint4(
        ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.x)), ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.x >> 16)),
        ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.y)), ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.y >> 16)));
    *reinterpret_cast<uint4*>(dst + (r << 7) + ((c16_hi ^ r7) << 4)) = make_uint4(
        ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.z)), ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.z >> 16)),
        ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.w)), ds_tc_e4m3x2_f16x2(static_cast<uint16_t>(v.w >> 16)));
  }
}

__device__ __forceinline__ void ds_tc_store_live_bf16(
    uint8_t* __restrict__ dst_base, const bf16* __restrict__ src_base,
    int64_t stride_t, int q_start, int kv_head, int num_live, int ptid) {
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int idx = ptid + step * 128;  // 0..1023 -> 64 rows x 16 chunks of 8 bf16
    const int r = idx >> 4;
    const int col16 = idx & 15;
    const int kb = col16 >> 3;
    const int c16 = col16 & 7;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r < num_live) {
      const bf16* ptr = src_base + static_cast<int64_t>(q_start + r) * stride_t + kv_head * kDsHeadDim + (col16 << 3);
      v = ds_tc_bf16x8_f16x8(*reinterpret_cast<const uint4*>(ptr));
    }
    *reinterpret_cast<uint4*>(dst_base + kb * 8192 + (r << 7) + ((c16 ^ (r & 7)) << 4)) = v;
  }
}

__device__ __forceinline__ void dspark_attn_paged_q16_tcgen05_impl(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const uint8_t* __restrict__ Cache,
    const int32_t* __restrict__ BlockTable,
    const int32_t* __restrict__ Lengths,
    float* __restrict__ OPart,
    float* __restrict__ LsePart,
    float k_scale,
    float v_scale,
    float softmax_scale,
    int64_t stride_q_t,
    int64_t stride_k_t,
    int64_t stride_v_t,
    int64_t stride_bt,
    int64_t kv_layer_offset,
    int64_t kv_page_stride,
    int64_t kv_slot_stride,
    int64_t kv_head_stride,
    int64_t kv_v_offset,
    int num_tokens,
    int num_splits) {
  constexpr int kQlen = 16;
  constexpr int kRows = kQlen * kDsGroup;  // 48
  constexpr int kActiveWarps = 3;
  constexpr uint32_t kIdescQK = ds_tc_idesc_f16(64, 64, 0, 0);
  constexpr uint32_t kIdescPV = ds_tc_idesc_f16(64, 128, 0, 1);

  const int split = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int seq = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_start = seq * kQlen;
  const int seqlen_k = Lengths[seq];

  auto store_empty_and_return = [&]() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid < kRows) {
      const int tok = tid / kDsGroup;
      const int head = kv_head * kDsGroup + (tid - tok * kDsGroup);
      const int token = q_start + tok;
      if (token < num_tokens) {
        LsePart[(static_cast<int64_t>(split) * num_tokens + token) * kDsHeads + head] = kDsNegInf;
      }
    }
  };

  if (seqlen_k <= 0) {
    store_empty_and_return();
    return;
  }

  const int prefix = (seqlen_k > kQlen) ? (seqlen_k - kQlen) : 0;
  const int num_live = seqlen_k - prefix;
  const int n_tiles_total = (prefix + kDsBN - 1) / kDsBN;
  const bool do_live = (split == num_splits - 1);

  const int base_tiles = n_tiles_total / num_splits;
  const int rem_tiles = n_tiles_total % num_splits;
  const int tile_start = split * base_tiles + (split < rem_tiles ? split : rem_tiles);
  const int tile_count = base_tiles + (split < rem_tiles ? 1 : 0);
  const int total_tiles = tile_count + (do_live ? 1 : 0);

  if (total_tiles <= 0) {
    store_empty_and_return();
    return;
  }

  extern __shared__ __align__(1024) uint8_t smem_dyn[];
  __shared__ uint32_t s_tmem;
  __shared__ uint64_t mbar_q_ready, mbar_k_full[2], mbar_k_empty[2], mbar_v_full[2], mbar_v_empty[2];
  __shared__ uint64_t mbar_s_full[2], mbar_p_full[2], mbar_o_full;

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(ds_tc_smem_u32(&s_tmem)), "n"(kDsTcAllocCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    ds_tc_mbar_init(&mbar_q_ready, kActiveWarps);
    for (int i = 0; i < 2; ++i) {
      ds_tc_mbar_init(&mbar_k_full[i], 4);
      ds_tc_mbar_init(&mbar_k_empty[i], 1);
      ds_tc_mbar_init(&mbar_v_full[i], 4);
      ds_tc_mbar_init(&mbar_v_empty[i], 1);
      ds_tc_mbar_init(&mbar_s_full[i], 1);
      ds_tc_mbar_init(&mbar_p_full[i], kActiveWarps);
    }
    ds_tc_mbar_init(&mbar_o_full, 1);
  }
  __syncthreads();

  const int32_t* bt = BlockTable + static_cast<int64_t>(seq) * stride_bt;
  const uint8_t* kv_h = Cache + kv_layer_offset + static_cast<int64_t>(kv_head) * kv_head_stride;

  uint8_t* sQ = smem_dyn + kDsTcOffQ;
  uint8_t* sK0 = smem_dyn + kDsTcOffK;
  uint8_t* sV0 = smem_dyn + kDsTcOffV;
  const uint32_t t_s0 = s_tmem;
  const uint32_t t_s1 = s_tmem + 64;
  const uint32_t t_o = s_tmem + 128;

  if (warp >= 4) {
    const int ptid = tid - 128;
    const int c_fp8 = ptid & 7;
    const int rb = ptid >> 3;
    const int cb = c_fp8 << 4;
    uint4 kr[4], vr[4];

    if (tile_count > 0) {
      const int k0 = tile_start * kDsBN;
      const uint8_t* p0 = kv_h + static_cast<int64_t>(bt[tile_start]) * kv_page_stride;
      const bool full0 = (k0 + kDsBN <= prefix);
      ds_tc_load_fp8_v4(kr, p0, kv_slot_stride, k0, prefix, rb, cb, full0);
      ds_tc_load_fp8_v4(vr, p0 + kv_v_offset, kv_slot_stride, k0, prefix, rb, cb, full0);
    }

    for (int it = 0; it < total_tiles; ++it) {
      const int st = it & 1;
      const int eph = ((it >> 1) & 1) ^ 1;
      const bool is_live = (it == tile_count);

      if (it >= 2) ds_tc_warp_wait(&mbar_k_empty[st], eph, lane);
      if (is_live) {
        ds_tc_store_live_bf16(sK0 + st * 16384, K, stride_k_t, q_start, kv_head, num_live, ptid);
      } else {
        ds_tc_cvt_store_v4(sK0 + st * 16384, kr, rb, c_fp8);
        if (it + 1 < tile_count) {
          const int nxt_pidx = tile_start + it + 1;
          const int nxt_k0 = nxt_pidx * kDsBN;
          const uint8_t* pn = kv_h + static_cast<int64_t>(bt[nxt_pidx]) * kv_page_stride;
          ds_tc_load_fp8_v4(kr, pn, kv_slot_stride, nxt_k0, prefix, rb, cb, nxt_k0 + kDsBN <= prefix);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      ds_tc_warp_arrive(&mbar_k_full[st], lane);

      if (it >= 2) ds_tc_warp_wait(&mbar_v_empty[st], eph, lane);
      if (is_live) {
        ds_tc_store_live_bf16(sV0 + st * 16384, V, stride_v_t, q_start, kv_head, num_live, ptid);
      } else {
        ds_tc_cvt_store_v4(sV0 + st * 16384, vr, rb, c_fp8);
        if (it + 1 < tile_count) {
          const int nxt_pidx = tile_start + it + 1;
          const int nxt_k0 = nxt_pidx * kDsBN;
          const uint8_t* pn = kv_h + static_cast<int64_t>(bt[nxt_pidx]) * kv_page_stride;
          ds_tc_load_fp8_v4(vr, pn + kv_v_offset, kv_slot_stride, nxt_k0, prefix, rb, cb, nxt_k0 + kDsBN <= prefix);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      ds_tc_warp_arrive(&mbar_v_full[st], lane);
    }
  } else if (warp == 3) {
    if (lane == 0) {
      ds_tc_mbar_wait(&mbar_q_ready, 0);
      const uint32_t qa0 = ds_tc_smem_u32(sQ);
      const uint32_t qa1 = qa0 + 8192;
      auto issue_qk = [&](int st, uint32_t ts) {
        const uint32_t ka0 = ds_tc_smem_u32(sK0 + st * 16384);
        const uint32_t ka1 = ka0 + 8192;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          ds_tc_umma_ss(ts, ds_tc_desc_kmaj(qa0 + ks * 32), ds_tc_desc_kmaj(ka0 + ks * 32), kIdescQK, ks == 0 ? 0u : 1u);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          ds_tc_umma_ss(ts, ds_tc_desc_kmaj(qa1 + ks * 32), ds_tc_desc_kmaj(ka1 + ks * 32), kIdescQK, 1u);
        }
        ds_tc_commit(&mbar_s_full[st]);
        ds_tc_commit(&mbar_k_empty[st]);
      };
      auto issue_pv = [&](int st, uint32_t ts, uint32_t acc0) {
        const uint32_t va0 = ds_tc_smem_u32(sV0 + st * 16384);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          ds_tc_umma_ts(t_o, ts + ks * 8, ds_tc_desc_mnmaj(va0 + ks * 16 * 128, 8192), kIdescPV, ks == 0 ? acc0 : 1u);
        }
        ds_tc_commit(&mbar_o_full);
        ds_tc_commit(&mbar_v_empty[st]);
      };

      ds_tc_mbar_wait(&mbar_k_full[0], 0);
      issue_qk(0, t_s0);
      for (int it = 0; it < total_tiles; ++it) {
        const int st = it & 1;
        const int ph = (it >> 1) & 1;
        const uint32_t ts = st ? t_s1 : t_s0;
        if (it + 1 < total_tiles) {
          const int nxt = st ^ 1;
          const int nph = ((it + 1) >> 1) & 1;
          ds_tc_mbar_wait(&mbar_k_full[nxt], nph);
          issue_qk(nxt, nxt ? t_s1 : t_s0);
        }
        ds_tc_mbar_wait(&mbar_p_full[st], ph);
        ds_tc_mbar_wait(&mbar_v_full[st], ph);
        issue_pv(st, ts, it == 0 ? 0u : 1u);
      }
    }
  } else {
    constexpr int kSThreads = kActiveWarps * 32;
    for (int idx = tid; idx < 64 * 16; idx += kSThreads) {
      const int m = idx >> 4;
      const int col16 = idx & 15;
      const int kb = col16 >> 3;
      const int c16 = col16 & 7;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < kRows) {
        const int tok = m / kDsGroup;
        const int token = q_start + tok;
        if (token < num_tokens) {
          const int head = kv_head * kDsGroup + (m - tok * kDsGroup);
          v = ds_tc_bf16x8_f16x8(*reinterpret_cast<const uint4*>(
              Q + static_cast<int64_t>(token) * stride_q_t + head * kDsHeadDim + (col16 << 3)));
        }
      }
      *reinterpret_cast<uint4*>(sQ + kb * 8192 + (m << 7) + ((c16 ^ (m & 7)) << 4)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    ds_tc_warp_arrive(&mbar_q_ready, lane);

    const int r8 = lane >> 2;
    const int c4 = lane & 3;
    const int m0 = warp * 16 + r8;
    const int m1 = m0 + 8;
    const int tok0 = m0 / kDsGroup;
    const int tok1 = m1 / kDsGroup;
    const int token0 = q_start + tok0;
    const int token1 = q_start + tok1;
    const bool valid0 = (m0 < kRows) && (token0 < num_tokens);
    const bool valid1 = (m1 < kRows) && (token1 < num_tokens);
    const int head0 = kv_head * kDsGroup + (m0 - tok0 * kDsGroup);
    const int head1 = kv_head * kDsGroup + (m1 - tok1 * kDsGroup);
    const float qk_scale_old = softmax_scale * k_scale * kDsLog2E;
    const float qk_scale_live = softmax_scale * kDsLog2E;
    float mi0 = kDsNegInf, mi1 = kDsNegInf, li0 = 0.0f, li1 = 0.0f;

    for (int it = 0; it < total_tiles; ++it) {
      const int st = it & 1;
      const int ph = (it >> 1) & 1;
      const uint32_t ts = st ? t_s1 : t_s0;
      const bool is_live = (it == tile_count);
      const int k0 = (tile_start + it) * kDsBN;
      const bool is_full = !is_live && (k0 + kDsBN <= prefix);

      ds_tc_warp_wait(&mbar_s_full[st], ph, lane);
      asm volatile("tcgen05.fence::after_thread_sync;");
      uint32_t sr[32];
      ds_tc_tmem_ld(ts, sr);
      float s0[16], s1[16];
      float rm0 = mi0, rm1 = mi1;

      if (is_full) {
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
          const float f00 = __uint_as_float(sr[blk * 4 + 0]) * qk_scale_old;
          const float f01 = __uint_as_float(sr[blk * 4 + 1]) * qk_scale_old;
          const float f10 = __uint_as_float(sr[blk * 4 + 2]) * qk_scale_old;
          const float f11 = __uint_as_float(sr[blk * 4 + 3]) * qk_scale_old;
          s0[blk * 2] = f00;
          s0[blk * 2 + 1] = f01;
          s1[blk * 2] = f10;
          s1[blk * 2 + 1] = f11;
          rm0 = fmaxf(rm0, fmaxf(f00, f01));
          rm1 = fmaxf(rm1, fmaxf(f10, f11));
        }
      } else {
        const float sc = is_live ? qk_scale_live : qk_scale_old;
        const int lim = is_live ? num_live : (prefix - k0);
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
          const int kl0 = (blk << 3) + (c4 << 1);
          const bool ok0 = (kl0 < lim);
          const bool ok1 = (kl0 + 1 < lim);
          const float f00 = ok0 ? (__uint_as_float(sr[blk * 4 + 0]) * sc) : kDsNegInf;
          const float f01 = ok1 ? (__uint_as_float(sr[blk * 4 + 1]) * sc) : kDsNegInf;
          const float f10 = ok0 ? (__uint_as_float(sr[blk * 4 + 2]) * sc) : kDsNegInf;
          const float f11 = ok1 ? (__uint_as_float(sr[blk * 4 + 3]) * sc) : kDsNegInf;
          s0[blk * 2] = f00;
          s0[blk * 2 + 1] = f01;
          s1[blk * 2] = f10;
          s1[blk * 2 + 1] = f11;
          rm0 = fmaxf(rm0, fmaxf(f00, f01));
          rm1 = fmaxf(rm1, fmaxf(f10, f11));
        }
      }

      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      const float ms0 = (rm0 == kDsNegInf) ? 0.0f : rm0;
      const float ms1 = (rm1 == kDsNegInf) ? 0.0f : rm1;
      const float alpha0 = (it == 0) ? 1.0f : ds_ex2_approx(mi0 - ms0);
      const float alpha1 = (it == 0) ? 1.0f : ds_ex2_approx(mi1 - ms1);
      mi0 = rm0;
      mi1 = rm1;

      uint32_t pr[16];
      float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const float p00 = (rm0 > kDsNegInf) ? ds_ex2_approx(s0[blk * 2] - ms0) : 0.0f;
        const float p01 = (rm0 > kDsNegInf) ? ds_ex2_approx(s0[blk * 2 + 1] - ms0) : 0.0f;
        const float p10 = (rm1 > kDsNegInf) ? ds_ex2_approx(s1[blk * 2] - ms1) : 0.0f;
        const float p11 = (rm1 > kDsNegInf) ? ds_ex2_approx(s1[blk * 2 + 1] - ms1) : 0.0f;
        sum0 += p00 + p01;
        sum1 += p10 + p11;
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        pr[blk * 2] = *reinterpret_cast<const uint32_t*>(&h0);
        pr[blk * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      li0 = __fmaf_rn(li0, alpha0, sum0);
      li1 = __fmaf_rn(li1, alpha1, sum1);

      if (it > 0) {
        ds_tc_warp_wait(&mbar_o_full, (it - 1) & 1, lane);
        asm volatile("tcgen05.fence::after_thread_sync;");
        const float om0 = is_live ? (alpha0 * v_scale) : alpha0;
        const float om1 = is_live ? (alpha1 * v_scale) : alpha1;
        if (__ballot_sync(0xffffffffu, (om0 != 1.0f) || (om1 != 1.0f)) != 0u) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            uint32_t or_[32];
            ds_tc_tmem_ld(t_o + half * 64, or_);
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
              or_[blk * 4 + 0] = __float_as_uint(__uint_as_float(or_[blk * 4 + 0]) * om0);
              or_[blk * 4 + 1] = __float_as_uint(__uint_as_float(or_[blk * 4 + 1]) * om0);
              or_[blk * 4 + 2] = __float_as_uint(__uint_as_float(or_[blk * 4 + 2]) * om1);
              or_[blk * 4 + 3] = __float_as_uint(__uint_as_float(or_[blk * 4 + 3]) * om1);
            }
            ds_tc_tmem_st_f32(t_o + half * 64, or_);
          }
        }
      }
      ds_tc_tmem_st_f16(ts, pr);
      asm volatile("tcgen05.fence::before_thread_sync;");
      ds_tc_warp_arrive(&mbar_p_full[st], lane);
    }

    ds_tc_warp_wait(&mbar_o_full, (total_tiles - 1) & 1, lane);
    asm volatile("tcgen05.fence::after_thread_sync; griddepcontrol.launch_dependents;" ::: "memory");
    const float out_v = do_live ? 1.0f : v_scale;
    const float sc0 = (li0 > 0.0f) ? (out_v / li0) : 0.0f;
    const float sc1 = (li1 > 0.0f) ? (out_v / li1) : 0.0f;
    const int64_t part0 = (static_cast<int64_t>(split) * num_tokens + token0) * kDsHeads + head0;
    const int64_t part1 = (static_cast<int64_t>(split) * num_tokens + token1) * kDsHeads + head1;
    if (c4 == 0) {
      if (valid0) LsePart[part0] = (li0 > 0.0f) ? (mi0 + ds_lg2_approx(li0)) : kDsNegInf;
      if (valid1) LsePart[part1] = (li1 > 0.0f) ? (mi1 + ds_lg2_approx(li1)) : kDsNegInf;
    }
    float* op0 = OPart + part0 * kDsHeadDim;
    float* op1 = OPart + part1 * kDsHeadDim;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint32_t or_[32];
      ds_tc_tmem_ld(t_o + half * 64, or_);
#pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const int d = half * 64 + blk * 8 + c4 * 2;
        if (valid0) {
          *reinterpret_cast<float2*>(op0 + d) =
              make_float2(__uint_as_float(or_[blk * 4 + 0]) * sc0, __uint_as_float(or_[blk * 4 + 1]) * sc0);
        }
        if (valid1) {
          *reinterpret_cast<float2*>(op1 + d) =
              make_float2(__uint_as_float(or_[blk * 4 + 2]) * sc1, __uint_as_float(or_[blk * 4 + 3]) * sc1);
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(s_tmem), "n"(kDsTcAllocCols));
  }
}

}  // namespace

#endif  // SM100 family (tcgen05)
