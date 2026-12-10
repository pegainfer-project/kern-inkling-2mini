// SPDX-License-Identifier: Apache-2.0
// SM103 (Blackwell) tcgen05 UMMA FP16 paged full-attention verify split-KV kernel (QLEN=16, 2 CTAs/SM).
// Layout: 95,744 B dynamic SMEM (sQ 16KB + 2x sK 32KB + 2x sV 32KB + 2x sRel 13.8KB) + 256 TMEM cols.
// Warps 0..2: Q load + online softmax + TMEM rescale + O epilogue (16 rows/warp, zero SMEM m/l).
// Warp 3: single-thread SS QK + TS PV UMMA issuer; Warps 4..7: decoupled FP8->FP16 KV + cp.async Rel producers.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kHeads = 24;
constexpr int kGroup = 3;
constexpr int kHeadDim = 128;
constexpr int kRelExtent = 1024;
constexpr int kPage = 64;
constexpr int kPRow = 72;
constexpr int64_t kKvPageBytes = 1179648LL;
constexpr int64_t kKvHalfPageBytes = 65536LL;
constexpr int64_t kKvHeadPageBytes = 8192LL;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kNegInf = -INFINITY;
constexpr int kAllocCols = 256;
constexpr int kMaxSeqSplits = 41;

constexpr int kOffQ = 0;
constexpr int kOffK = 16384;
constexpr int kOffV = 49152;
constexpr int kOffRel = 81920;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t make_desc_sw128_kmaj(uint32_t a) {
  return (0x40004040ULL << 32) | uint64_t(0x00010000u | ((a >> 4) & 0x3FFFu));
}

__device__ __forceinline__ uint64_t make_desc_sw128_mnmaj(uint32_t a, uint32_t lbo) {
  return (0x40004040ULL << 32) | uint64_t(((lbo >> 4) << 16) | ((a >> 4) & 0x3FFFu));
}

__device__ __forceinline__ constexpr uint32_t make_idesc_f16(int M, int N, int am, int bm) {
  return (1u << 4) | (uint32_t(am) << 15) | (uint32_t(bm) << 16)
      | (uint32_t(N >> 3) << 17) | (uint32_t(M >> 4) << 24);
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_f16x2(uint16_t raw) {
  uint32_t o;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(o) : "h"(raw));
  return o;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t b) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
  const __half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
  return make_uint4(
      bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y),
      bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
}

__device__ __forceinline__ uint4 ld_gmem_nc_v4(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_u32(dst)), "l"(src), "r"(sz) : "memory");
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

__device__ __forceinline__ void mbar_init(uint64_t* m, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(m)), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(m)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* m, int phase) {
  const uint32_t addr = smem_u32(m);
  asm volatile(
      "{\n\t.reg .pred p;\n\tL_MB:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra L_MB;\n\t}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void warp_mbar_wait(uint64_t* m, int phase, int lane) {
  if (lane == 0) mbar_wait(m, phase);
  __syncwarp();
}

__device__ __forceinline__ void warp_mbar_arrive(uint64_t* m, int lane) {
  __syncwarp();
  if (lane == 0) mbar_arrive(m);
}

__device__ __forceinline__ void tcgen05_commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
               :: "r"(smem_u32(m)) : "memory");
}

__device__ __forceinline__ void umma_ss_f16(uint32_t tc, uint64_t da, uint64_t db, uint32_t id, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
      :: "r"(tc), "l"(da), "l"(db), "r"(id), "r"(acc) : "memory");
}

__device__ __forceinline__ void umma_ts_f16(uint32_t tc, uint32_t ta, uint64_t db, uint32_t id, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
      :: "r"(tc), "r"(ta), "l"(db), "r"(id), "r"(acc) : "memory");
}

__device__ __forceinline__ void tmem_ld_16x256_x8(uint32_t addr, uint32_t (&r)[32]) {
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

__device__ __forceinline__ void tmem_st_16x256_x8(uint32_t addr, const uint32_t (&r)[32]) {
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

__device__ __forceinline__ void tmem_st_16x128_x8(uint32_t addr, const uint32_t (&r)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x128b.x8.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
      :: "r"(addr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
         "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;");
}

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

__device__ __forceinline__ SplitPlan locate_split(
    const int32_t* __restrict__ SeqLens, int seqs, int total_splits, int gsplit) {
  int sum_p = 0, active = 0;
  for (int r = 0; r < seqs; ++r) {
    const int p = seq_pages(SeqLens, r);
    sum_p += p;
    active += (p > 0);
  }
  const int spare = total_splits - active;
  int rem = gsplit;
  for (int r = 0; r < seqs; ++r) {
    const int p = seq_pages(SeqLens, r);
    const int ns = (p > 0)
        ? min(1 + ((spare > 0 && sum_p > 0) ? static_cast<int>((static_cast<int64_t>(spare) * p) / sum_p) : 0),
              kMaxSeqSplits)
        : 0;
    if (rem < ns) return {r, rem, ns, p};
    rem -= ns;
  }
  return {-1, 0, 0, 0};
}

__device__ __forceinline__ void compute_dyn_splits_smem(
    const int32_t* __restrict__ SeqLens, int seqs, int total_splits,
    int* __restrict__ sh_sp, int* __restrict__ sh_np) {
  int sum_p = 0, active = 0;
  for (int r = 0; r < seqs; ++r) {
    const int p = seq_pages(SeqLens, r);
    sh_np[r] = p;
    sh_sp[r] = (p > 0);
    sum_p += p;
    active += (p > 0);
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
    for (int left = rem_s - used; left > 0; --left) {
      int best = -1;
      for (int r = 0; r < seqs; ++r) {
        if (sh_np[r] > 0 &&
            (best < 0 || static_cast<int64_t>(sh_np[r]) * sh_sp[best] > static_cast<int64_t>(sh_np[best]) * sh_sp[r])) {
          best = r;
        }
      }
      if (best < 0) break;
      sh_sp[best] += 1;
    }
  }
}

template <bool IS_V>
__device__ __forceinline__ void load_half_v4(
    uint4 (&raw)[4], const uint8_t* __restrict__ kv_h, int page, int k0, int seqlen_k, int rb, int cb, bool full_valid) {
  const bool pok = (page >= 0);
  const uint8_t* base = kv_h + (pok ? static_cast<int64_t>(page) : 0LL) * kKvPageBytes
      + (IS_V ? kKvHalfPageBytes : 0LL) + cb;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r = rb + (s << 4);
    const bool ok = pok && (full_valid || ((k0 + r) < seqlen_k));
    raw[s] = ok ? ld_gmem_nc_v4(base + static_cast<int64_t>(r) * kHeadDim) : make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void cvt_store_v4(uint8_t* __restrict__ dst_base, const uint4 (&raw)[4], int rb, int c_fp8) {
  uint8_t* dst = dst_base + (c_fp8 >> 2) * 8192;
  const int c16_lo = (c_fp8 & 3) << 1;
  const int c16_hi = c16_lo + 1;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r = rb + (s << 4);
    const int r7 = r & 7;
    const uint4 v = raw[s];
    *reinterpret_cast<uint4*>(dst + (r << 7) + ((c16_lo ^ r7) << 4)) = make_uint4(
        cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.x)), cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.x >> 16)),
        cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.y)), cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.y >> 16)));
    *reinterpret_cast<uint4*>(dst + (r << 7) + ((c16_hi ^ r7) << 4)) = make_uint4(
        cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.z)), cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.z >> 16)),
        cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.w)), cvt_e4m3x2_f16x2(static_cast<uint16_t>(v.w >> 16)));
  }
}

template <int QLEN>
__device__ __forceinline__ void cp_async_rel_128(
    bf16* __restrict__ dst_rel, const bf16* __restrict__ Rel, int q_start, int kv_head, int past, int k0, int ptid) {
  constexpr int kRows = QLEN * kGroup;
#pragma unroll
  for (int idx = ptid; idx < kRows * 9; idx += 128) {
    const int m = idx / 9;
    const int chunk = idx - m * 9;
    const int tok = m / kGroup;
    const int head = kv_head * kGroup + (m - tok * kGroup);
    const int d_lo = (past + tok) - (k0 + 63);
    const int d_c = (d_lo & ~7) + (chunk << 3);
    const bool ok = (static_cast<unsigned>(d_c) < static_cast<unsigned>(kRelExtent));
    const int64_t off = static_cast<int64_t>(q_start + tok) * (kHeads * kRelExtent)
        + static_cast<int64_t>(head) * kRelExtent;
    cp_async_cg_16_pred(dst_rel + m * kPRow + (chunk << 3), Rel + off + (ok ? d_c : 0), ok ? 16 : 0);
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int QLEN>
__device__ __forceinline__ void run_full_verify_tcgen05(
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
  constexpr int kRows = QLEN * kGroup;
  constexpr int kActiveWarps = (kRows + 15) / 16;
  constexpr uint32_t kIdescQK = make_idesc_f16(64, 64, 0, 0);
  constexpr uint32_t kIdescPV = make_idesc_f16(64, 128, 0, 1);

  extern __shared__ __align__(1024) uint8_t smem_dyn[];
  __shared__ uint32_t s_tmem;
  __shared__ uint64_t mbar_q_ready, mbar_k_full[2], mbar_k_empty[2], mbar_v_full[2], mbar_v_empty[2];
  __shared__ uint64_t mbar_s_full[2], mbar_p_full[2], mbar_o_full;
  __shared__ int s_plan_buf[16];

  const int gsplit = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int seqs = (QLEN == 16) ? (num_tokens >> 4) : (num_tokens / QLEN);

  int req = 0, split = gsplit, num_splits = total_splits, n_pages = 0;
  if (seqs <= 1) {
    const int sl = SeqLens[0];
    n_pages = (sl > 0) ? ((sl + kPage - 1) >> 6) : 0;
  } else if (seqs > 8) {
    SplitPlan* sh_p = reinterpret_cast<SplitPlan*>(s_plan_buf);
    if (tid == 0) *sh_p = locate_split(SeqLens, seqs, total_splits, gsplit);
    __syncthreads();
    const SplitPlan pl = *sh_p;
    if (pl.req < 0) {
      asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
      return;
    }
    req = pl.req;
    split = pl.split;
    num_splits = pl.num_splits;
    n_pages = pl.n_pages;
  } else {
    int* sh_sp = s_plan_buf;
    int* sh_np = s_plan_buf + 8;
    if (tid == 0) compute_dyn_splits_smem(SeqLens, seqs, total_splits, sh_sp, sh_np);
    __syncthreads();
    int rem = gsplit;
    req = -1;
    for (int r = 0; r < seqs; ++r) {
      const int sp_r = sh_sp[r];
      if (rem < sp_r) {
        req = r;
        split = rem;
        num_splits = sp_r;
        n_pages = sh_np[r];
        break;
      }
      rem -= sp_r;
    }
    if (req < 0) {
      asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
      return;
    }
  }

  const int q_start = req * QLEN;
  const int seqlen_k = SeqLens[req];
  const int base_pages = (num_splits > 0) ? (n_pages / num_splits) : 0;
  const int rem_pages = (num_splits > 0) ? (n_pages % num_splits) : 0;
  const int page_start = split * base_pages + (split < rem_pages ? split : rem_pages);
  const int page_count = base_pages + (split < rem_pages ? 1 : 0);
  const int page_end = page_start + page_count;

  if (page_count <= 0) {
    asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
    if (tid < kRows) {
      const int tok = tid / kGroup;
      const int head = kv_head * kGroup + (tid - tok * kGroup);
      LsePart[(static_cast<int64_t>(split) * num_tokens + (q_start + tok)) * kHeads + head] = kNegInf;
    }
    return;
  }

  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_u32(&s_tmem)), "n"(kAllocCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    mbar_init(&mbar_q_ready, kActiveWarps);
    for (int i = 0; i < 2; ++i) {
      mbar_init(&mbar_k_full[i], 4);
      mbar_init(&mbar_k_empty[i], 1);
      mbar_init(&mbar_v_full[i], 4);
      mbar_init(&mbar_v_empty[i], 1);
      mbar_init(&mbar_s_full[i], 1);
      mbar_init(&mbar_p_full[i], kActiveWarps);
    }
    mbar_init(&mbar_o_full, 1);
  }
  __syncthreads();

  const int past = seqlen_k - QLEN;
  const int n_bulk_pages = (past >= kRelExtent - 1) ? ((past - (kRelExtent - 1)) >> 6) : 0;
  const int bulk_end = (page_end < n_bulk_pages) ? page_end : n_bulk_pages;
  const int bulk_count = (bulk_end > page_start) ? (bulk_end - page_start) : 0;
  const int32_t* bt = BlockTable + static_cast<int64_t>(req) * table_width;
  const uint8_t* kv_h = KVState + static_cast<int64_t>(kv_head) * kKvHeadPageBytes;

  uint8_t* sQ = smem_dyn + kOffQ;
  uint8_t* sK0 = smem_dyn + kOffK;
  uint8_t* sV0 = smem_dyn + kOffV;
  bf16* sRel0 = reinterpret_cast<bf16*>(smem_dyn + kOffRel);
  const uint32_t t_s0 = s_tmem;
  const uint32_t t_s1 = s_tmem + 64;
  const uint32_t t_o = s_tmem + 128;

  if (warp >= 4) {
    const int ptid = tid - 128;
    const int c_fp8 = ptid & 7;
    const int rb = ptid >> 3;
    const int cb = c_fp8 << 4;
    uint4 kr[4], vr[4];
    const int p0 = bt[page_start];
    if (bulk_count > 0) {
      load_half_v4<false>(kr, kv_h, p0, page_start << 6, seqlen_k, rb, cb, true);
      load_half_v4<true>(vr, kv_h, p0, page_start << 6, seqlen_k, rb, cb, true);
      asm volatile("griddepcontrol.wait;" ::: "memory");
    } else {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      load_half_v4<false>(kr, kv_h, p0, page_start << 6, seqlen_k, rb, cb, false);
      load_half_v4<true>(vr, kv_h, p0, page_start << 6, seqlen_k, rb, cb, false);
    }
    for (int it = 0; it < page_count; ++it) {
      const int st = it & 1;
      const int eph = ((it >> 1) & 1) ^ 1;
      const int p_idx = page_start + it;
      const bool is_bulk = (it < bulk_count);
      if (it >= 2) warp_mbar_wait(&mbar_k_empty[st], eph, lane);
      if (!is_bulk) {
        cp_async_rel_128<QLEN>(sRel0 + st * (48 * kPRow), Rel, q_start, kv_head, past, p_idx << 6, ptid);
      }
      cvt_store_v4(sK0 + st * 16384, kr, rb, c_fp8);
      const int nxt_p = (it + 1 < page_count) ? bt[p_idx + 1] : -1;
      const bool nxt_bulk = (it + 1 < bulk_count);
      if (it + 1 < page_count) {
        load_half_v4<false>(kr, kv_h, nxt_p, (p_idx + 1) << 6, seqlen_k, rb, cb, nxt_bulk);
      }
      if (!is_bulk) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      warp_mbar_arrive(&mbar_k_full[st], lane);

      if (it >= 2) warp_mbar_wait(&mbar_v_empty[st], eph, lane);
      cvt_store_v4(sV0 + st * 16384, vr, rb, c_fp8);
      if (it + 1 < page_count) {
        load_half_v4<true>(vr, kv_h, nxt_p, (p_idx + 1) << 6, seqlen_k, rb, cb, nxt_bulk);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      warp_mbar_arrive(&mbar_v_full[st], lane);
    }
  } else if (warp == 3) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (lane == 0) {
      mbar_wait(&mbar_q_ready, 0);
      const uint32_t qa0 = smem_u32(sQ);
      const uint32_t qa1 = qa0 + 8192;
      auto issue_qk = [&](int st, uint32_t ts, bool release_k_now) {
        const uint32_t ka0 = smem_u32(sK0 + st * 16384);
        const uint32_t ka1 = ka0 + 8192;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          umma_ss_f16(ts, make_desc_sw128_kmaj(qa0 + ks * 32), make_desc_sw128_kmaj(ka0 + ks * 32), kIdescQK, ks == 0 ? 0u : 1u);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          umma_ss_f16(ts, make_desc_sw128_kmaj(qa1 + ks * 32), make_desc_sw128_kmaj(ka1 + ks * 32), kIdescQK, 1u);
        }
        tcgen05_commit(&mbar_s_full[st]);
        if (release_k_now) tcgen05_commit(&mbar_k_empty[st]);
      };
      auto issue_pv = [&](int st, uint32_t ts, uint32_t acc0) {
        const uint32_t va0 = smem_u32(sV0 + st * 16384);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          umma_ts_f16(t_o, ts + ks * 8, make_desc_sw128_mnmaj(va0 + ks * 16 * 128, 8192), kIdescPV, ks == 0 ? acc0 : 1u);
        }
        tcgen05_commit(&mbar_o_full);
        tcgen05_commit(&mbar_v_empty[st]);
      };

      mbar_wait(&mbar_k_full[0], 0);
      issue_qk(0, t_s0, 0 < bulk_count);
      for (int it = 0; it < page_count; ++it) {
        const int st = it & 1;
        const int ph = (it >> 1) & 1;
        const uint32_t ts = st ? t_s1 : t_s0;
        if (it + 1 < page_count) {
          const int nxt = st ^ 1;
          const int nph = ((it + 1) >> 1) & 1;
          mbar_wait(&mbar_k_full[nxt], nph);
          issue_qk(nxt, nxt ? t_s1 : t_s0, (it + 1) < bulk_count);
        }
        mbar_wait(&mbar_p_full[st], ph);
        if (it >= bulk_count) mbar_arrive(&mbar_k_empty[st]);
        mbar_wait(&mbar_v_full[st], ph);
        issue_pv(st, ts, it == 0 ? 0u : 1u);
      }
    }
  } else if (warp < kActiveWarps) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    constexpr int kSThreads = kActiveWarps * 32;
    for (int idx = tid; idx < 64 * 16; idx += kSThreads) {
      const int m = idx >> 4;
      const int col16 = idx & 15;
      const int kb = col16 >> 3;
      const int c16 = col16 & 7;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < kRows) {
        const int tok = m / kGroup;
        const int head = kv_head * kGroup + (m - tok * kGroup);
        v = bf16x8_to_f16x8(*reinterpret_cast<const uint4*>(
            Q + (static_cast<int64_t>(q_start + tok) * kHeads + head) * kHeadDim + (col16 << 3)));
      }
      *reinterpret_cast<uint4*>(sQ + kb * 8192 + (m << 7) + ((c16 ^ (m & 7)) << 4)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    warp_mbar_arrive(&mbar_q_ready, lane);

    const int r8 = lane >> 2;
    const int c4 = lane & 3;
    const int m0 = warp * 16 + r8;
    const int m1 = m0 + 8;
    const bool valid0 = (m0 < kRows);
    const bool valid1 = (m1 < kRows);
    const int tok0 = valid0 ? (m0 / kGroup) : 0;
    const int tok1 = valid1 ? (m1 / kGroup) : 0;
    const int head0 = valid0 ? (kv_head * kGroup + (m0 - tok0 * kGroup)) : 0;
    const int head1 = valid1 ? (kv_head * kGroup + (m1 - tok1 * kGroup)) : 0;
    const float qk_scale = sm_scale * kLog2E;
    float mi0 = kNegInf, mi1 = kNegInf, li0 = 0.0f, li1 = 0.0f;

    for (int it = 0; it < page_count; ++it) {
      const int st = it & 1;
      const int ph = (it >> 1) & 1;
      const int p_idx = page_start + it;
      const uint32_t ts = st ? t_s1 : t_s0;
      const bool page_ok = (bt[p_idx] >= 0);
      const bool is_bulk = (it < bulk_count);

      warp_mbar_wait(&mbar_s_full[st], ph, lane);
      asm volatile("tcgen05.fence::after_thread_sync;");
      uint32_t sr[32];
      tmem_ld_16x256_x8(ts, sr);
      float s0[16], s1[16];
      float rm0 = mi0, rm1 = mi1;

      if (is_bulk) {
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
          const float f00 = page_ok ? (__uint_as_float(sr[blk * 4 + 0]) * qk_scale) : kNegInf;
          const float f01 = page_ok ? (__uint_as_float(sr[blk * 4 + 1]) * qk_scale) : kNegInf;
          const float f10 = page_ok ? (__uint_as_float(sr[blk * 4 + 2]) * qk_scale) : kNegInf;
          const float f11 = page_ok ? (__uint_as_float(sr[blk * 4 + 3]) * qk_scale) : kNegInf;
          s0[blk * 2] = f00;
          s0[blk * 2 + 1] = f01;
          s1[blk * 2] = f10;
          s1[blk * 2 + 1] = f11;
          rm0 = fmaxf(rm0, fmaxf(f00, f01));
          rm1 = fmaxf(rm1, fmaxf(f10, f11));
        }
      } else {
        const int k0 = p_idx << 6;
        const int sh0 = ((past + tok0) - (k0 + 63)) & 7;
        const int sh1 = ((past + tok1) - (k0 + 63)) & 7;
        const bf16* rm_0 = sRel0 + st * (48 * kPRow) + (valid0 ? m0 : 0) * kPRow;
        const bf16* rm_1 = sRel0 + st * (48 * kPRow) + (valid1 ? m1 : 0) * kPRow;
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
          const int kl0 = (blk << 3) + (c4 << 1);
          const int ka0 = k0 + kl0;
          const int ka1 = ka0 + 1;
          const int rev0 = 63 - kl0;
          const bool kv0 = page_ok && (ka0 < seqlen_k);
          const bool kv1 = page_ok && (ka1 < seqlen_k);
          const float f00 = (valid0 && kv0 && past + tok0 >= ka0)
              ? __fmaf_rn(__uint_as_float(sr[blk * 4 + 0]), qk_scale, __bfloat162float(rm_0[rev0 + sh0]) * kLog2E)
              : kNegInf;
          const float f01 = (valid0 && kv1 && past + tok0 >= ka1)
              ? __fmaf_rn(__uint_as_float(sr[blk * 4 + 1]), qk_scale, __bfloat162float(rm_0[rev0 - 1 + sh0]) * kLog2E)
              : kNegInf;
          const float f10 = (valid1 && kv0 && past + tok1 >= ka0)
              ? __fmaf_rn(__uint_as_float(sr[blk * 4 + 2]), qk_scale, __bfloat162float(rm_1[rev0 + sh1]) * kLog2E)
              : kNegInf;
          const float f11 = (valid1 && kv1 && past + tok1 >= ka1)
              ? __fmaf_rn(__uint_as_float(sr[blk * 4 + 3]), qk_scale, __bfloat162float(rm_1[rev0 - 1 + sh1]) * kLog2E)
              : kNegInf;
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
      const float ms0 = (rm0 == kNegInf) ? 0.0f : rm0;
      const float ms1 = (rm1 == kNegInf) ? 0.0f : rm1;
      const float alpha0 = (it == 0) ? 1.0f : ex2_approx(mi0 - ms0);
      const float alpha1 = (it == 0) ? 1.0f : ex2_approx(mi1 - ms1);
      mi0 = rm0;
      mi1 = rm1;

      uint32_t pr[16];
      float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const float p00 = (rm0 > kNegInf) ? ex2_approx(s0[blk * 2] - ms0) : 0.0f;
        const float p01 = (rm0 > kNegInf) ? ex2_approx(s0[blk * 2 + 1] - ms0) : 0.0f;
        const float p10 = (rm1 > kNegInf) ? ex2_approx(s1[blk * 2] - ms1) : 0.0f;
        const float p11 = (rm1 > kNegInf) ? ex2_approx(s1[blk * 2 + 1] - ms1) : 0.0f;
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
        warp_mbar_wait(&mbar_o_full, (it - 1) & 1, lane);
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (__ballot_sync(0xffffffffu, (alpha0 < 1.0f) || (alpha1 < 1.0f)) != 0u) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            uint32_t or_[32];
            tmem_ld_16x256_x8(t_o + half * 64, or_);
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
              or_[blk * 4 + 0] = __float_as_uint(__uint_as_float(or_[blk * 4 + 0]) * alpha0);
              or_[blk * 4 + 1] = __float_as_uint(__uint_as_float(or_[blk * 4 + 1]) * alpha0);
              or_[blk * 4 + 2] = __float_as_uint(__uint_as_float(or_[blk * 4 + 2]) * alpha1);
              or_[blk * 4 + 3] = __float_as_uint(__uint_as_float(or_[blk * 4 + 3]) * alpha1);
            }
            tmem_st_16x256_x8(t_o + half * 64, or_);
          }
        }
      }
      tmem_st_16x128_x8(ts, pr);
      asm volatile("tcgen05.fence::before_thread_sync;");
      warp_mbar_arrive(&mbar_p_full[st], lane);
    }

    warp_mbar_wait(&mbar_o_full, (page_count - 1) & 1, lane);
    asm volatile("tcgen05.fence::after_thread_sync; griddepcontrol.launch_dependents;" ::: "memory");
    const float sc0 = (li0 > 0.0f) ? (v_scale / li0) : 0.0f;
    const float sc1 = (li1 > 0.0f) ? (v_scale / li1) : 0.0f;
    const int64_t part0 = (static_cast<int64_t>(split) * num_tokens + (q_start + tok0)) * kHeads + head0;
    const int64_t part1 = (static_cast<int64_t>(split) * num_tokens + (q_start + tok1)) * kHeads + head1;
    if (c4 == 0) {
      if (valid0) LsePart[part0] = (li0 > 0.0f) ? (mi0 + lg2_approx(li0)) : kNegInf;
      if (valid1) LsePart[part1] = (li1 > 0.0f) ? (mi1 + lg2_approx(li1)) : kNegInf;
    }
    float* op0 = OPart + part0 * kHeadDim;
    float* op1 = OPart + part1 * kHeadDim;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint32_t or_[32];
      tmem_ld_16x256_x8(t_o + half * 64, or_);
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
  } else {
    asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(s_tmem), "n"(kAllocCols));
  }
}

#endif  // __CUDA_ARCH__ >= 1000

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 2) kern_attn_full_verify_split_q16_tcgen05(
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  run_full_verify_tcgen05<16>(
      Q, KVState, Rel, BlockTable, SeqLens, OPart, LsePart,
      num_tokens, table_width, sm_scale, v_scale, total_splits);
#else
  (void)Q; (void)KVState; (void)Rel; (void)BlockTable; (void)SeqLens;
  (void)OPart; (void)LsePart; (void)num_tokens; (void)table_width;
  (void)sm_scale; (void)v_scale; (void)total_splits;
#endif
}
