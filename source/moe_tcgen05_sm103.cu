// SPDX-License-Identifier: Apache-2.0
// SM103 (GB300, sm_103a) 2-CTA/SM persistent warp-specialized static-3D-TMA tcgen05 grouped GEMM
// for low-M Inkling-2-Mini MoE (NVFP4 block16 Layers 0..19 & MXFP8 block32 Layers 20..23):
//   - Zero prepare_args kernel, zero on-device TMA tensormap updates, zero fence.proxy.tensormap
//   - Static 3D CUtensorMap (SWIZZLE_128B, L2_256B) over B_weights [E=128, N=2304, K_bytes]
//   - 1D bulk TMA for pre-swizzled SFB_weights [E, N/128, scale_k/4, 512B]
//   - Single-expert proportional chunking across 2 CTAs/SM (grid=304) -> 0 cross-expert CTAs for T<=32
//   - Expert-resident activations (sB_exp in SMEM + SFB_ALL in TMEM), loaded once per expert for
//     active rows [0..m_rows) only; SFB_ALL populated lazily on tile 0 inside the K-loop (0 upfront stall)
//   - W_TMA_A runs before griddepcontrol.wait to overlap weight HBM fetch with moe_quant / swiglu_quant

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>

namespace {

constexpr int kNumExperts = 128;
constexpr int kMaxEnTasks = 160;

struct alignas(128) Nvfp4Tcgen05Params {
  CUtensorMap tmap_w;
  const uint8_t* A_acts;
  const uint8_t* SFA_acts;
  const uint8_t* SFB_weights;
  __nv_bfloat16* D_out;
  const int* m_indptr;
  const float* x_amax;
  const float* w_amax;
  const float* w_denom;
  int N;
  int K;
  int E;
  uint32_t _pad[13];
};

static_assert(sizeof(Nvfp4Tcgen05Params) == 256);
static_assert(offsetof(Nvfp4Tcgen05Params, tmap_w) == 0);
static_assert(offsetof(Nvfp4Tcgen05Params, A_acts) == 128);
static_assert(offsetof(Nvfp4Tcgen05Params, SFA_acts) == 136);
static_assert(offsetof(Nvfp4Tcgen05Params, SFB_weights) == 144);
static_assert(offsetof(Nvfp4Tcgen05Params, D_out) == 152);
static_assert(offsetof(Nvfp4Tcgen05Params, m_indptr) == 160);
static_assert(offsetof(Nvfp4Tcgen05Params, x_amax) == 168);
static_assert(offsetof(Nvfp4Tcgen05Params, w_amax) == 176);
static_assert(offsetof(Nvfp4Tcgen05Params, w_denom) == 184);
static_assert(offsetof(Nvfp4Tcgen05Params, N) == 192);
static_assert(offsetof(Nvfp4Tcgen05Params, K) == 196);
static_assert(offsetof(Nvfp4Tcgen05Params, E) == 200);

struct alignas(128) Mxfp8Tcgen05Params {
  CUtensorMap tmap_w;
  const uint8_t* A_acts;
  const uint8_t* SFA_acts;
  const uint8_t* SFB_weights;
  __nv_bfloat16* D_out;
  const int* m_indptr;
  int N;
  int K;
  int E;
  uint32_t _pad[19];
};

static_assert(sizeof(Mxfp8Tcgen05Params) == 256);
static_assert(offsetof(Mxfp8Tcgen05Params, tmap_w) == 0);
static_assert(offsetof(Mxfp8Tcgen05Params, A_acts) == 128);
static_assert(offsetof(Mxfp8Tcgen05Params, SFA_acts) == 136);
static_assert(offsetof(Mxfp8Tcgen05Params, SFB_weights) == 144);
static_assert(offsetof(Mxfp8Tcgen05Params, D_out) == 152);
static_assert(offsetof(Mxfp8Tcgen05Params, m_indptr) == 160);
static_assert(offsetof(Mxfp8Tcgen05Params, N) == 168);
static_assert(offsetof(Mxfp8Tcgen05Params, K) == 172);
static_assert(offsetof(Mxfp8Tcgen05Params, E) == 176);

struct EnTask {
  uint16_t expert;
  uint16_t m_off;
  uint16_t local_r_off;
  uint16_t m_rows;
  uint32_t sf_row_base;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t smem_addr) {
  return (0x40004040ULL << 32) | uint64_t(0x00010000u | ((smem_addr >> 4) & 0x3FFFu));
}

__device__ __forceinline__ uint64_t make_desc_utccp(uint32_t smem_addr) {
  return (0x00004008ULL << 32) | uint64_t(0x00010000u | ((smem_addr >> 4) & 0x3FFFu));
}

__device__ __forceinline__ void mbar_init(uint64_t* m, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(m)), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(m)) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(smem_u32(m)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* m, int parity) {
  uint32_t addr = smem_u32(m);
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "L_MBAR_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
      "@!p bra L_MBAR_WAIT;\n\t"
      "}\n" :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t smem_dst, const CUtensorMap* tmap, int c0, int c1, int c2, uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];"
      :: "r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void tma_load_1d(
    uint32_t smem_dst, const void* gmem_src, uint32_t bytes, uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];"
      :: "r"(smem_dst), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
      : "memory");
}

template <int kTileN>
__device__ __forceinline__ void build_en_tasks_warp(
    const int* s_indptr, EnTask* s_tasks, int* s_num_tasks, int lane) {
  int base = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    int e = g * 32 + lane;
    int m0 = s_indptr[e];
    int m1 = s_indptr[e + 1];
    int m = m1 - m0;
    unsigned big_mask = __ballot_sync(0xFFFFFFFFu, m > kTileN);
    if (big_mask == 0u) {
      unsigned act_mask = __ballot_sync(0xFFFFFFFFu, m > 0);
      if (m > 0) {
        int pos = base + __popc(act_mask & ((1u << lane) - 1u));
        uint32_t sf_base = uint32_t(((m0 + e * 127) / 128) * 128);
        s_tasks[pos] = EnTask{uint16_t(e), uint16_t(m0), 0u, uint16_t(m), sf_base};
      }
      base += __popc(act_mask);
    } else {
      if (lane == 0) {
        for (int ee = g * 32; ee < g * 32 + 32; ++ee) {
          int em0 = s_indptr[ee];
          int em = s_indptr[ee + 1] - em0;
          if (em <= 0) continue;
          uint32_t sf_base = uint32_t(((em0 + ee * 127) / 128) * 128);
          for (int off = 0; off < em; off += kTileN) {
            int rows = (em - off < kTileN) ? (em - off) : kTileN;
            s_tasks[base++] = EnTask{
                uint16_t(ee), uint16_t(em0 + off), uint16_t(off), uint16_t(rows), sf_base};
          }
        }
      }
      base = __shfl_sync(0xFFFFFFFFu, base, 0);
    }
  }
  if (lane == 0) *s_num_tasks = base;
}

__device__ __forceinline__ void assign_cta_tiles(
    int bid, int grid, int num_tasks, int n_m_tiles, int& tile_begin, int& tile_end) {
  if (num_tasks <= 0) {
    tile_begin = tile_end = 0;
    return;
  }
  if (num_tasks <= grid) {
    const int max_total_chunks = num_tasks * n_m_tiles;
    const int eff_grid = (grid < max_total_chunks) ? grid : max_total_chunks;
    if (bid >= eff_grid) {
      tile_begin = tile_end = 0;
      return;
    }
    const int base_c = eff_grid / num_tasks;
    const int rem_c = eff_grid - base_c * num_tasks;
    const int hi_ctas = rem_c * (base_c + 1);
    int tid_e, c, n_c;
    if (bid < hi_ctas) {
      n_c = base_c + 1;
      tid_e = bid / n_c;
      c = bid - tid_e * n_c;
    } else {
      n_c = base_c;
      int rem_b = bid - hi_ctas;
      tid_e = rem_c + rem_b / n_c;
      c = rem_b - (tid_e - rem_c) * n_c;
    }
    const int mb = (c * n_m_tiles) / n_c;
    const int me = ((c + 1) * n_m_tiles) / n_c;
    tile_begin = tid_e * n_m_tiles + mb;
    tile_end = tid_e * n_m_tiles + me;
  } else {
    const int total_tiles = num_tasks * n_m_tiles;
    tile_begin = (bid * total_tiles) / grid;
    tile_end = ((bid + 1) * total_tiles) / grid;
  }
}

template <int kTileN>
__device__ __forceinline__ void tmem_load_acc(uint32_t t_acc, float (&out)[kTileN]) {
  static_assert(kTileN == 8 || kTileN == 16);
  if constexpr (kTileN == 8) {
    uint32_t r[8];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "r"(t_acc));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = __uint_as_float(r[j]);
  } else {
    uint32_t r[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(t_acc));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
#pragma unroll
    for (int j = 0; j < 16; ++j) out[j] = __uint_as_float(r[j]);
  }
}

template <int kK, int kTileN, int kStages>
__device__ __forceinline__ void nvfp4_tcgen05_v2_impl(const Nvfp4Tcgen05Params& p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  constexpr int kKBytes = kK / 2;
  constexpr int kKTiles = (kK + 255) / 256;          // 9 (w13) or 5 (w2)
  constexpr int kScaleK = kK / 16;                   // 144 (w13) or 72 (w2)
  constexpr int kSfAtomsK = kScaleK / 4;             // 36 (w13) or 18 (w2)
  constexpr bool kHasHalfTail = ((kK % 256) != 0);
  constexpr int kStageBytesA = 128 * 128;            // 16384
  constexpr int kStageBytesSFA = 2048;               // 4 x 512B atoms
  constexpr int kTileBytesB = kTileN * 128;          // 1024 (N8) or 2048 (N16)
  constexpr int kExpBytesB = kKTiles * kTileBytesB;
  constexpr int kExpBytesSFB = kSfAtomsK * 512;
  constexpr uint32_t kIdesc = (kTileN == 8) ? 0x08020480u : 0x08040480u;
  constexpr int kAllocCols = 256;

  extern __shared__ __align__(1024) uint8_t smem_dyn[];
  uint8_t* sA_base = smem_dyn;
  uint8_t* sB_exp = sA_base + kStages * kStageBytesA;
  uint8_t* sSFA_base = sB_exp + kExpBytesB;
  uint8_t* sSFB_exp = sSFA_base + kStages * kStageBytesSFA;

  __shared__ int s_indptr[kNumExperts + 1];
  __shared__ EnTask s_tasks[kMaxEnTasks];
  __shared__ int s_num_tasks;
  __shared__ uint32_t s_tmem_base;
  __shared__ uint64_t mbar_a_full[kStages];
  __shared__ uint64_t mbar_stage_empty[kStages];
  __shared__ uint64_t mbar_b_ready;
  __shared__ uint64_t mbar_b_empty;
  __shared__ uint64_t mbar_acc_full[2];
  __shared__ uint64_t mbar_acc_empty[2];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid <= kNumExperts) {
    s_indptr[tid] = p.m_indptr[tid];
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_u32(&s_tmem_base)), "n"(kAllocCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid < kStages) {
    mbar_init(&mbar_a_full[tid], 1);
    mbar_init(&mbar_stage_empty[tid], 1);
  }
  if (tid == 0) {
    mbar_init(&mbar_b_ready, 1);
    mbar_init(&mbar_b_empty, 1);
    mbar_init(&mbar_acc_full[0], 1);
    mbar_init(&mbar_acc_full[1], 1);
    mbar_init(&mbar_acc_empty[0], 4);
    mbar_init(&mbar_acc_empty[1], 4);
  }
  // Zero sB_exp and sSFB_exp once across all 224 threads (~10 STS.128/thread = ~15 ns)
  // so W_ACT_B only loads active rows [0..m_rows) (up to 8x less work!).
  for (int i = tid; i < kExpBytesB / 16; i += 224) {
    *reinterpret_cast<uint4*>(sB_exp + i * 16) = make_uint4(0, 0, 0, 0);
  }
  for (int i = tid; i < kExpBytesSFB / 16; i += 224) {
    *reinterpret_cast<uint4*>(sSFB_exp + i * 16) = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  if (warp == 0) {
    build_en_tasks_warp<kTileN>(s_indptr, s_tasks, &s_num_tasks, lane);
  }
  __syncthreads();

  const int num_tasks = s_num_tasks;
  const int n_m_tiles = p.N >> 7;
  int tile_begin, tile_end;
  assign_cta_tiles(blockIdx.x, gridDim.x, num_tasks, n_m_tiles, tile_begin, tile_end);

  const int64_t sfb_expert_stride = int64_t(p.N) * kScaleK;

  if (tile_begin < tile_end) {
    if (warp == 4) {
      if (lane == 0) {
        int pipe_idx = 0;
        for (int t = tile_begin; t < tile_end; ++t) {
          const int task_id = t / n_m_tiles;
          const int m_tile = t - task_id * n_m_tiles;
          const int expert = int(s_tasks[task_id].expert);
          const uint8_t* sfb_mt_base =
              p.SFB_weights + int64_t(expert) * sfb_expert_stride +
              int64_t(m_tile) * kSfAtomsK * 512;
          const int m_off_row = m_tile << 7;
#pragma unroll 1
          for (int k = 0; k < kKTiles; ++k) {
            const int stage = pipe_idx % kStages;
            const int empty_phase = ((pipe_idx / kStages) & 1) ^ 1;
            mbar_wait(&mbar_stage_empty[stage], empty_phase);
            uint32_t mb = smem_u32(&mbar_a_full[stage]);
            const uint32_t sf_bytes = (kHasHalfTail && k == kKTiles - 1) ? 1024u : 2048u;
            mbar_expect_tx(&mbar_a_full[stage], uint32_t(kStageBytesA) + sf_bytes);
            tma_load_3d(smem_u32(sA_base + stage * kStageBytesA), &p.tmap_w,
                        k << 7, m_off_row, expert, mb);
            tma_load_1d(smem_u32(sSFA_base + stage * kStageBytesSFA),
                        sfb_mt_base + int64_t(k) * 2048, sf_bytes, mb);
            ++pipe_idx;
          }
        }
      }
    } else if (warp == 5) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      int prev_task = -1;
      int b_empty_phase = 1;
      bool first_expert = true;
      for (int t = tile_begin; t < tile_end; ++t) {
        const int task_id = t / n_m_tiles;
        if (task_id == prev_task) continue;
        prev_task = task_id;

        if (lane == 0) mbar_wait(&mbar_b_empty, b_empty_phase);
        __syncwarp();
        b_empty_phase ^= 1;

        const EnTask task = s_tasks[task_id];
        const int m_off = int(task.m_off);
        const int m_rows = int(task.m_rows);
        const int local_r_off = int(task.local_r_off);
        const uint8_t* sfa_exp_base = p.SFA_acts + int64_t(task.sf_row_base) * kScaleK;

        if (first_expert) {
          // Fast path (100% of CTAs when num_tasks <= grid): sB_exp & sSFB_exp already zeroed!
          // Load ONLY active rows [0..m_rows) across all K!
          constexpr int kU4PerRow = kKBytes / 16;  // 72 (w13) or 36 (w2)
          const int total_u4 = m_rows * kU4PerRow;
          for (int idx = lane; idx < total_u4; idx += 32) {
            const int r = idx / kU4PerRow;
            const int col16 = idx - r * kU4PerRow;
            const int k = col16 >> 3;
            const int c16 = col16 & 7;
            uint4 v = *reinterpret_cast<const uint4*>(
                p.A_acts + int64_t(m_off + r) * kKBytes + (col16 << 4));
            const int dst_off = k * kTileBytesB + (r << 7) + ((c16 ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(sB_exp + dst_off) = v;
          }
          const int total_sf = m_rows * kSfAtomsK;
          for (int idx = lane; idx < total_sf; idx += 32) {
            const int r = idx / kSfAtomsK;
            const int a = idx - r * kSfAtomsK;
            const int lr = local_r_off + r;
            const int64_t atom_id = int64_t(lr >> 7) * kSfAtomsK + a;
            const int in_atom = ((lr & 31) << 4) + (((lr >> 5) & 3) << 2);
            uint32_t sf4 = *reinterpret_cast<const uint32_t*>(sfa_exp_base + atom_id * 512 + in_atom);
            *reinterpret_cast<uint32_t*>(sSFB_exp + a * 512 + (r << 4)) = sf4;
          }
          first_expert = false;
        } else {
          // Multi-expert fallback (only when num_tasks > grid): overwrite all kTileN rows cleanly.
          for (int k = 0; k < kKTiles; ++k) {
            uint8_t* sB_dst = sB_exp + k * kTileBytesB;
            const int k_byte = k << 7;
            const int valid_c16 = (kHasHalfTail && k == kKTiles - 1) ? 4 : 8;
            constexpr int kNumU4 = kTileN * 8;
            for (int idx = lane; idx < kNumU4; idx += 32) {
              const int r = idx >> 3;
              const int c16 = idx & 7;
              uint4 v = make_uint4(0, 0, 0, 0);
              if (r < m_rows && c16 < valid_c16) {
                v = *reinterpret_cast<const uint4*>(
                    p.A_acts + int64_t(m_off + r) * kKBytes + k_byte + (c16 << 4));
              }
              *reinterpret_cast<uint4*>(sB_dst + (r << 7) + ((c16 ^ (r & 7)) << 4)) = v;
            }
          }
          const int total_sf = kSfAtomsK * kTileN;
          for (int idx = lane; idx < total_sf; idx += 32) {
            const int a = idx / kTileN;
            const int r = idx - a * kTileN;
            uint32_t sf4 = 0u;
            if (r < m_rows) {
              const int lr = local_r_off + r;
              const int64_t atom_id = int64_t(lr >> 7) * kSfAtomsK + a;
              const int in_atom = ((lr & 31) << 4) + (((lr >> 5) & 3) << 2);
              sf4 = *reinterpret_cast<const uint32_t*>(sfa_exp_base + atom_id * 512 + in_atom);
            }
            *reinterpret_cast<uint32_t*>(sSFB_exp + a * 512 + (r << 4)) = sf4;
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&mbar_b_ready);
      }
    } else if (warp == 6) {
      if (lane == 0) {
        const uint32_t tb = s_tmem_base;
        const uint32_t sfb_smem_base = smem_u32(sSFB_exp);
        int pipe_idx = 0;
        int tile_i = 0;
        int prev_task = -1;
        int b_ready_phase = 0;

        for (int t = tile_begin; t < tile_end; ++t) {
          const int task_id = t / n_m_tiles;
          bool need_sfb_copy = false;
          if (task_id != prev_task) {
            mbar_wait(&mbar_b_ready, b_ready_phase);
            b_ready_phase ^= 1;
            prev_task = task_id;
            need_sfb_copy = true;
          }

          const int acc_buf = tile_i & 1;
          const int acc_empty_phase = ((tile_i >> 1) & 1) ^ 1;
          mbar_wait(&mbar_acc_empty[acc_buf], acc_empty_phase);
          const uint32_t t_acc = tb + uint32_t(acc_buf * 16);

#pragma unroll 1
          for (int k = 0; k < kKTiles; ++k) {
            const int stage = pipe_idx % kStages;
            const int full_phase = (pipe_idx / kStages) & 1;
            mbar_wait(&mbar_a_full[stage], full_phase);

            const uint32_t t_sfa_base = tb + 32u + uint32_t((k & 1) * 16);
            const uint32_t t_sfb_base = tb + 64u + uint32_t(k * 16);
            const uint32_t sfa_addr = smem_u32(sSFA_base + stage * kStageBytesSFA);
            const uint64_t da = make_desc_sw128(smem_u32(sA_base + stage * kStageBytesA));
            const uint64_t db = make_desc_sw128(smem_u32(sB_exp + k * kTileBytesB));

            const bool is_tail = (kHasHalfTail && k == kKTiles - 1);
            if (!is_tail) {
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                             :: "r"(t_sfa_base + uint32_t(i * 4)),
                                "l"(make_desc_utccp(sfa_addr + uint32_t(i * 512))));
                if (need_sfb_copy) {
                  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                               :: "r"(t_sfb_base + uint32_t(i * 4)),
                                  "l"(make_desc_utccp(sfb_smem_base + uint32_t((k * 4 + i) * 512))));
                }
              }
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const uint32_t acc_en = (k > 0 || i > 0) ? 1u : 0u;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p;\n\t"
                    "setp.ne.b32 p, %4, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t"
                    "}\n"
                    :: "r"(t_acc), "l"(da + 2 * i), "l"(db + 2 * i), "r"(kIdesc),
                       "r"(acc_en), "r"(t_sfa_base + uint32_t(i * 4)), "r"(t_sfb_base + uint32_t(i * 4)));
              }
            } else {
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                             :: "r"(t_sfa_base + uint32_t(i * 4)),
                                "l"(make_desc_utccp(sfa_addr + uint32_t(i * 512))));
                if (need_sfb_copy) {
                  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                               :: "r"(t_sfb_base + uint32_t(i * 4)),
                                  "l"(make_desc_utccp(sfb_smem_base + uint32_t((k * 4 + i) * 512))));
                }
              }
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                const uint32_t acc_en = (k > 0 || i > 0) ? 1u : 0u;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p;\n\t"
                    "setp.ne.b32 p, %4, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t"
                    "}\n"
                    :: "r"(t_acc), "l"(da + 2 * i), "l"(db + 2 * i), "r"(kIdesc),
                       "r"(acc_en), "r"(t_sfa_base + uint32_t(i * 4)), "r"(t_sfb_base + uint32_t(i * 4)));
              }
            }

            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                         :: "r"(smem_u32(&mbar_stage_empty[stage])));
            ++pipe_idx;
          }
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                       :: "r"(smem_u32(&mbar_acc_full[acc_buf])));

          if (t + 1 < tile_end && ((t + 1) / n_m_tiles) != task_id) {
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                         :: "r"(smem_u32(&mbar_b_empty)));
          }
          ++tile_i;
        }
      }
    } else {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const uint32_t tb = s_tmem_base;
      const float rcp_denom = __frcp_rn(__fmul_rn(1536.0f, *p.w_denom));
      int tile_i = 0;
      for (int t = tile_begin; t < tile_end; ++t) {
        const int task_id = t / n_m_tiles;
        const int m_tile = t - task_id * n_m_tiles;
        const EnTask task = s_tasks[task_id];
        const int acc_buf = tile_i & 1;
        const int acc_full_phase = (tile_i >> 1) & 1;

        if (lane == 0) mbar_wait(&mbar_acc_full[acc_buf], acc_full_phase);
        __syncwarp();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        float acc[kTileN];
        tmem_load_acc<kTileN>(tb + uint32_t(acc_buf * 16), acc);

        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&mbar_acc_empty[acc_buf]);

        const float w_amax_e = p.w_amax[task.expert];
        const int m_off = int(task.m_off);
        const int m_rows = int(task.m_rows);
        const int col = (m_tile << 7) + tid;
#pragma unroll
        for (int r = 0; r < kTileN; ++r) {
          if (r < m_rows) {
            const float scale = __fmul_rn(__fmul_rn(p.x_amax[m_off + r], w_amax_e), rcp_denom);
            p.D_out[int64_t(m_off + r) * p.N + col] = __float2bfloat16_rn(__fmul_rn(acc[r], scale));
          }
        }
        ++tile_i;
      }
    }
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(s_tmem_base), "n"(kAllocCols));
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <int kK, int kTileN, int kStages>
__device__ __forceinline__ void mxfp8_tcgen05_v2_impl(const Mxfp8Tcgen05Params& p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  constexpr int kKTiles = kK / 128;                  // 18 (w13) or 9 (w2)
  constexpr int kScaleK = kK / 32;                   // 72 (w13) or 36 (w2)
  constexpr int kSfAtomsK = kScaleK / 4;             // 18 (w13) or 9 (w2)
  constexpr int kStageBytesA = 128 * 128;            // 16384
  constexpr int kStageBytesSFA = 512;                // 1 x 512B atom
  constexpr int kTileBytesB = kTileN * 128;          // 1024 (N8) or 2048 (N16)
  constexpr int kExpBytesB = kKTiles * kTileBytesB;
  constexpr int kExpBytesSFB = kSfAtomsK * 512;
  constexpr uint32_t kIdescBase = (kTileN == 8) ? 0x08820000u : 0x08840000u;
  constexpr int kAllocCols = 128;

  extern __shared__ __align__(1024) uint8_t smem_dyn[];
  uint8_t* sA_base = smem_dyn;
  uint8_t* sB_exp = sA_base + kStages * kStageBytesA;
  uint8_t* sSFA_base = sB_exp + kExpBytesB;
  uint8_t* sSFB_exp = sSFA_base + kStages * kStageBytesSFA;

  __shared__ int s_indptr[kNumExperts + 1];
  __shared__ EnTask s_tasks[kMaxEnTasks];
  __shared__ int s_num_tasks;
  __shared__ uint32_t s_tmem_base;
  __shared__ uint64_t mbar_a_full[kStages];
  __shared__ uint64_t mbar_stage_empty[kStages];
  __shared__ uint64_t mbar_b_ready;
  __shared__ uint64_t mbar_b_empty;
  __shared__ uint64_t mbar_acc_full[2];
  __shared__ uint64_t mbar_acc_empty[2];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid <= kNumExperts) {
    s_indptr[tid] = p.m_indptr[tid];
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_u32(&s_tmem_base)), "n"(kAllocCols));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid < kStages) {
    mbar_init(&mbar_a_full[tid], 1);
    mbar_init(&mbar_stage_empty[tid], 1);
  }
  if (tid == 0) {
    mbar_init(&mbar_b_ready, 1);
    mbar_init(&mbar_b_empty, 1);
    mbar_init(&mbar_acc_full[0], 1);
    mbar_init(&mbar_acc_full[1], 1);
    mbar_init(&mbar_acc_empty[0], 4);
    mbar_init(&mbar_acc_empty[1], 4);
  }
  for (int i = tid; i < kExpBytesB / 16; i += 224) {
    *reinterpret_cast<uint4*>(sB_exp + i * 16) = make_uint4(0, 0, 0, 0);
  }
  for (int i = tid; i < kExpBytesSFB / 16; i += 224) {
    *reinterpret_cast<uint4*>(sSFB_exp + i * 16) = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  if (warp == 0) {
    build_en_tasks_warp<kTileN>(s_indptr, s_tasks, &s_num_tasks, lane);
  }
  __syncthreads();

  const int num_tasks = s_num_tasks;
  const int n_m_tiles = p.N >> 7;
  int tile_begin, tile_end;
  assign_cta_tiles(blockIdx.x, gridDim.x, num_tasks, n_m_tiles, tile_begin, tile_end);

  const int64_t sfb_expert_stride = int64_t(p.N) * kScaleK;

  if (tile_begin < tile_end) {
    if (warp == 4) {
      if (lane == 0) {
        int pipe_idx = 0;
        for (int t = tile_begin; t < tile_end; ++t) {
          const int task_id = t / n_m_tiles;
          const int m_tile = t - task_id * n_m_tiles;
          const int expert = int(s_tasks[task_id].expert);
          const uint8_t* sfb_mt_base =
              p.SFB_weights + int64_t(expert) * sfb_expert_stride +
              int64_t(m_tile) * kSfAtomsK * 512;
          const int m_off_row = m_tile << 7;
#pragma unroll 1
          for (int k = 0; k < kKTiles; ++k) {
            const int stage = pipe_idx % kStages;
            const int empty_phase = ((pipe_idx / kStages) & 1) ^ 1;
            mbar_wait(&mbar_stage_empty[stage], empty_phase);
            uint32_t mb = smem_u32(&mbar_a_full[stage]);
            mbar_expect_tx(&mbar_a_full[stage], kStageBytesA + kStageBytesSFA);
            tma_load_3d(smem_u32(sA_base + stage * kStageBytesA), &p.tmap_w,
                        k << 7, m_off_row, expert, mb);
            tma_load_1d(smem_u32(sSFA_base + stage * kStageBytesSFA),
                        sfb_mt_base + int64_t(k) * 512, kStageBytesSFA, mb);
            ++pipe_idx;
          }
        }
      }
    } else if (warp == 5) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      int prev_task = -1;
      int b_empty_phase = 1;
      bool first_expert = true;
      for (int t = tile_begin; t < tile_end; ++t) {
        const int task_id = t / n_m_tiles;
        if (task_id == prev_task) continue;
        prev_task = task_id;

        if (lane == 0) mbar_wait(&mbar_b_empty, b_empty_phase);
        __syncwarp();
        b_empty_phase ^= 1;

        const EnTask task = s_tasks[task_id];
        const int m_off = int(task.m_off);
        const int m_rows = int(task.m_rows);
        const int local_r_off = int(task.local_r_off);
        const uint8_t* sfa_exp_base = p.SFA_acts + int64_t(task.sf_row_base) * kScaleK;

        if (first_expert) {
          constexpr int kU4PerRow = kK / 16;  // 144 (w13) or 72 (w2)
          const int total_u4 = m_rows * kU4PerRow;
          for (int idx = lane; idx < total_u4; idx += 32) {
            const int r = idx / kU4PerRow;
            const int col16 = idx - r * kU4PerRow;
            const int k = col16 >> 3;
            const int c16 = col16 & 7;
            uint4 v = *reinterpret_cast<const uint4*>(
                p.A_acts + int64_t(m_off + r) * kK + (col16 << 4));
            const int dst_off = k * kTileBytesB + (r << 7) + ((c16 ^ (r & 7)) << 4);
            *reinterpret_cast<uint4*>(sB_exp + dst_off) = v;
          }
          const int total_sf = m_rows * kSfAtomsK;
          for (int idx = lane; idx < total_sf; idx += 32) {
            const int r = idx / kSfAtomsK;
            const int a = idx - r * kSfAtomsK;
            const int lr = local_r_off + r;
            const int64_t atom_id = int64_t(lr >> 7) * kSfAtomsK + a;
            const int in_atom = ((lr & 31) << 4) + (((lr >> 5) & 3) << 2);
            uint32_t sf4 = *reinterpret_cast<const uint32_t*>(sfa_exp_base + atom_id * 512 + in_atom);
            *reinterpret_cast<uint32_t*>(sSFB_exp + a * 512 + (r << 4)) = sf4;
          }
          first_expert = false;
        } else {
          for (int k = 0; k < kKTiles; ++k) {
            uint8_t* sB_dst = sB_exp + k * kTileBytesB;
            constexpr int kNumU4 = kTileN * 8;
            for (int idx = lane; idx < kNumU4; idx += 32) {
              const int r = idx >> 3;
              const int c16 = idx & 7;
              uint4 v = make_uint4(0, 0, 0, 0);
              if (r < m_rows) {
                v = *reinterpret_cast<const uint4*>(
                    p.A_acts + int64_t(m_off + r) * kK + (k << 7) + (c16 << 4));
              }
              *reinterpret_cast<uint4*>(sB_dst + (r << 7) + ((c16 ^ (r & 7)) << 4)) = v;
            }
          }
          const int total_sf = kSfAtomsK * kTileN;
          for (int idx = lane; idx < total_sf; idx += 32) {
            const int a = idx / kTileN;
            const int r = idx - a * kTileN;
            uint32_t sf4 = 0u;
            if (r < m_rows) {
              const int lr = local_r_off + r;
              const int64_t atom_id = int64_t(lr >> 7) * kSfAtomsK + a;
              const int in_atom = ((lr & 31) << 4) + (((lr >> 5) & 3) << 2);
              sf4 = *reinterpret_cast<const uint32_t*>(sfa_exp_base + atom_id * 512 + in_atom);
            }
            *reinterpret_cast<uint32_t*>(sSFB_exp + a * 512 + (r << 4)) = sf4;
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&mbar_b_ready);
      }
    } else if (warp == 6) {
      if (lane == 0) {
        const uint32_t tb = s_tmem_base;
        const uint32_t sfb_smem_base = smem_u32(sSFB_exp);
        int pipe_idx = 0;
        int tile_i = 0;
        int prev_task = -1;
        int b_ready_phase = 0;

        for (int t = tile_begin; t < tile_end; ++t) {
          const int task_id = t / n_m_tiles;
          bool need_sfb_copy = false;
          if (task_id != prev_task) {
            mbar_wait(&mbar_b_ready, b_ready_phase);
            b_ready_phase ^= 1;
            prev_task = task_id;
            need_sfb_copy = true;
          }

          const int acc_buf = tile_i & 1;
          const int acc_empty_phase = ((tile_i >> 1) & 1) ^ 1;
          mbar_wait(&mbar_acc_empty[acc_buf], acc_empty_phase);
          const uint32_t t_acc = tb + uint32_t(acc_buf * 16);

#pragma unroll 1
          for (int k = 0; k < kKTiles; ++k) {
            const int stage = pipe_idx % kStages;
            const int full_phase = (pipe_idx / kStages) & 1;
            mbar_wait(&mbar_a_full[stage], full_phase);

            const uint32_t t_sfa = tb + 32u + uint32_t((k & 1) * 4);
            const uint32_t t_sfb = tb + 40u + uint32_t(k * 4);
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                         :: "r"(t_sfa), "l"(make_desc_utccp(smem_u32(sSFA_base + stage * kStageBytesSFA))));
            if (need_sfb_copy) {
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                           :: "r"(t_sfb), "l"(make_desc_utccp(sfb_smem_base + uint32_t(k * 512))));
            }

            const uint64_t da = make_desc_sw128(smem_u32(sA_base + stage * kStageBytesA));
            const uint64_t db = make_desc_sw128(smem_u32(sB_exp + k * kTileBytesB));
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const uint32_t idesc = kIdescBase | (uint32_t(ks) << 29) | (uint32_t(ks) << 4);
              const uint32_t acc_en = (k > 0 || ks > 0) ? 1u : 0u;
              asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t"
                  "}\n"
                  :: "r"(t_acc), "l"(da + 2 * ks), "l"(db + 2 * ks), "r"(idesc),
                     "r"(acc_en), "r"(t_sfa), "r"(t_sfb));
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                         :: "r"(smem_u32(&mbar_stage_empty[stage])));
            ++pipe_idx;
          }
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                       :: "r"(smem_u32(&mbar_acc_full[acc_buf])));

          if (t + 1 < tile_end && ((t + 1) / n_m_tiles) != task_id) {
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];"
                         :: "r"(smem_u32(&mbar_b_empty)));
          }
          ++tile_i;
        }
      }
    } else {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const uint32_t tb = s_tmem_base;
      int tile_i = 0;
      for (int t = tile_begin; t < tile_end; ++t) {
        const int task_id = t / n_m_tiles;
        const int m_tile = t - task_id * n_m_tiles;
        const EnTask task = s_tasks[task_id];
        const int acc_buf = tile_i & 1;
        const int acc_full_phase = (tile_i >> 1) & 1;

        if (lane == 0) mbar_wait(&mbar_acc_full[acc_buf], acc_full_phase);
        __syncwarp();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        float acc[kTileN];
        tmem_load_acc<kTileN>(tb + uint32_t(acc_buf * 16), acc);

        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&mbar_acc_empty[acc_buf]);

        const int m_off = int(task.m_off);
        const int m_rows = int(task.m_rows);
        const int col = (m_tile << 7) + tid;
#pragma unroll
        for (int r = 0; r < kTileN; ++r) {
          if (r < m_rows) {
            p.D_out[int64_t(m_off + r) * p.N + col] = __float2bfloat16_rn(acc[r]);
          }
        }
        ++tile_i;
      }
    }
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(s_tmem_base), "n"(kAllocCols));
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

// Dynamic SMEM requirements (all fit 2 CTAs/SM on GB300 228KB SMEM):
//   moe_nvfp4_tcgen05_w13_n8:  4*(16384+2048) + 9*1024 + 36*512 = 101,376 B
//   moe_nvfp4_tcgen05_w2_n8:   4*(16384+2048) + 5*1024 + 18*512 =  88,064 B
//   moe_nvfp4_tcgen05_w13_n16: 4*(16384+2048) + 9*2048 + 36*512 = 110,592 B
//   moe_nvfp4_tcgen05_w2_n16:  4*(16384+2048) + 5*2048 + 18*512 =  93,184 B
//   moe_mxfp8_tcgen05_w13_n8:  4*(16384+512)  + 18*1024 + 18*512 = 95,232 B
//   moe_mxfp8_tcgen05_w2_n8:   4*(16384+512)  +  9*1024 +  9*512 = 81,408 B
//   moe_mxfp8_tcgen05_w13_n16: 3*(16384+512)  + 18*2048 + 18*512 = 96,768 B
//   moe_mxfp8_tcgen05_w2_n16:  4*(16384+512)  +  9*2048 +  9*512 = 90,624 B

extern "C" __global__ void __launch_bounds__(224, 2)
moe_nvfp4_tcgen05_w13_n8(const __grid_constant__ Nvfp4Tcgen05Params p) {
  nvfp4_tcgen05_v2_impl<2304, 8, 4>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_nvfp4_tcgen05_w2_n8(const __grid_constant__ Nvfp4Tcgen05Params p) {
  nvfp4_tcgen05_v2_impl<1152, 8, 4>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_nvfp4_tcgen05_w13_n16(const __grid_constant__ Nvfp4Tcgen05Params p) {
  nvfp4_tcgen05_v2_impl<2304, 16, 4>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_nvfp4_tcgen05_w2_n16(const __grid_constant__ Nvfp4Tcgen05Params p) {
  nvfp4_tcgen05_v2_impl<1152, 16, 4>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_mxfp8_tcgen05_w13_n8(const __grid_constant__ Mxfp8Tcgen05Params p) {
  mxfp8_tcgen05_v2_impl<2304, 8, 4>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_mxfp8_tcgen05_w2_n8(const __grid_constant__ Mxfp8Tcgen05Params p) {
  mxfp8_tcgen05_v2_impl<1152, 8, 4>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_mxfp8_tcgen05_w13_n16(const __grid_constant__ Mxfp8Tcgen05Params p) {
  mxfp8_tcgen05_v2_impl<2304, 16, 3>(p);
}

extern "C" __global__ void __launch_bounds__(224, 2)
moe_mxfp8_tcgen05_w2_n16(const __grid_constant__ Mxfp8Tcgen05Params p) {
  mxfp8_tcgen05_v2_impl<1152, 16, 4>(p);
}
