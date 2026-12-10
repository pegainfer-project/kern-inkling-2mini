/***************************************************************************************************
 * Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// Forked from CUTLASS examples/77_blackwell_fmha/kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp:
// raw kernel params (prebuilt CUtensorMaps + device SeqLens), split / row offsets derived in-kernel,
// per-tile trip count from BulkMask (zero-trip tiles write O 0 / LSE -inf), no epilogue warp
// (correction stores O and frees TMEM).
#pragma once

#include <cuda.h>
#include "cutlass/cutlass.h"
#include "cute/layout.hpp"
#include "cutlass/arch/arch.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"

#include "fmha_common.hpp"
#include "mask.hpp"
#include "tile_scheduler.hpp"

namespace bulk_fmha {

using namespace cute;

// Raw kernel parameter block (passed by value, __grid_constant__); CUtensorMap is 128-byte aligned.
struct KernelParams {
  CUtensorMap tma_q;      //   0  Q  [tokens_max, 24, 128] bf16
  CUtensorMap tma_k;      // 128  Kd [kv_rows, 8, 128] bf16
  CUtensorMap tma_v;      // 256  Vd [kv_rows, 8, 128] bf16
  const int* seq_lens;    // 384  seq_lens[0] = seqlen_k (past + tokens)
  float* o_split;         // 392  [S, tokens, 24, 128] f32
  float* lse_split;       // 400  [S, tokens, 24] f32 (log2 domain)
  int tokens;             // 408
  int splits;             // 412  S
  float scale;            // 416  softmax scale (natural-log domain, e.g. 1/sqrt(128))
  int max_keys;           // 420  chunks with kmax > max_keys are skipped (no tiles)
};
static_assert(offsetof(KernelParams, tma_k) == 128 && offsetof(KernelParams, tma_v) == 256);
static_assert(offsetof(KernelParams, seq_lens) == 384 && offsetof(KernelParams, o_split) == 392);
static_assert(offsetof(KernelParams, lse_split) == 400 && offsetof(KernelParams, tokens) == 408);
static_assert(offsetof(KernelParams, splits) == 412 && offsetof(KernelParams, scale) == 416);
static_assert(offsetof(KernelParams, max_keys) == 420);
static_assert(alignof(KernelParams) == alignof(CUtensorMap) && sizeof(KernelParams) == 512);

struct Schedule {
  enum class WarpRole { Softmax0, Softmax1, Correction, MMA, Load, Empty };

  static constexpr WarpRole warp_idx_to_WarpRole(int warp_idx) {
    int wg_idx = warp_idx / 4;
    if (wg_idx == 0) return WarpRole::Softmax0;
    if (wg_idx == 1) return WarpRole::Softmax1;
    if (wg_idx == 2) return WarpRole::Correction;
    if (warp_idx == 12) return WarpRole::MMA;
    if (warp_idx == 13) return WarpRole::Load;
    return WarpRole::Empty;
  }

  static const int NumWarpsSoftmax = 4;
  static const int NumWarpsCorrection = 4;
#ifndef BULK_FMHA_REGS_SOFTMAX
#define BULK_FMHA_REGS_SOFTMAX 200
#define BULK_FMHA_REGS_CORRECTION 80
#endif
  static const int NumRegsSoftmax = BULK_FMHA_REGS_SOFTMAX;
  static const int NumRegsCorrection = BULK_FMHA_REGS_CORRECTION;
  static const int NumRegsOther = 32;
  static const int NumWarps = 16;
};

template <class CollectiveMainloop, class TileScheduler>
struct FmhaKernel {
  using Mainloop = CollectiveMainloop;
  using TileShape = typename Mainloop::TileShape;
  using Load = typename Mainloop::Load;
  using WarpRole = Schedule::WarpRole;
  using Params = KernelParams;
  using ProblemShape = cute::tuple<int, int, _128, cute::tuple<_3, _8>>;

  static const int NumWarpsSoftmax = Schedule::NumWarpsSoftmax;
  static const int NumWarpsCorrection = Schedule::NumWarpsCorrection;
  static const int NumWarps = Schedule::NumWarps;
  static const int MinBlocksPerMultiprocessor = 1;
  static const int MaxThreadsPerBlock = NumWarps * cutlass::NumThreadsPerWarp;
  static constexpr int kTileM = get<0>(TileShape{});
  static constexpr int kKvRows = bulk::kMaxKeys;

  using ClusterShape = typename Mainloop::ClusterShape;
  using TmemAllocator = cute::TMEM::Allocator1Sm;

  // The kernel reinterprets the raw CUtensorMaps as cute TMA atoms: descriptor at offset 0, static aux params.
  static_assert(is_static<decltype(std::declval<typename Load::TMA_Q>().aux_params_.g_stride_)>::value);
  static_assert(is_static<decltype(std::declval<typename Load::TMA_K>().aux_params_.g_stride_)>::value);
  static_assert(is_static<decltype(std::declval<typename Load::TMA_V>().aux_params_.g_stride_)>::value);

  struct SharedStorage {
    typename Mainloop::TensorStorage mainloop;
    struct PipelineStorage {
      alignas(16) typename Mainloop::PipelineQ::SharedStorage load_q;
      alignas(16) typename Mainloop::PipelineKV::SharedStorage load_kv;
      alignas(16) typename Mainloop::PipelineS::SharedStorage mma_s0;
      alignas(16) typename Mainloop::PipelineS::SharedStorage mma_s1;
      alignas(16) typename Mainloop::PipelineC::SharedStorage s0_corr;
      alignas(16) typename Mainloop::PipelineC::SharedStorage s1_corr;
      alignas(16) typename Mainloop::PipelineO::SharedStorage mma_corr;
      alignas(16) typename Mainloop::OrderBarrierSoftmax::SharedStorage order_s01;
    } pipelines;
    uint32_t tmem_base_ptr;
  };

  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  // Host: encode the three tensor maps (fixed dims) exactly as the kernel expects them.
  static void encode_tma(const cutlass::bfloat16_t* q, const cutlass::bfloat16_t* kd, const cutlass::bfloat16_t* vd,
                         int tokens_max, int kv_rows, CUtensorMap* tq, CUtensorMap* tk, CUtensorMap* tv) {
    auto t = Load::make(ProblemShape{tokens_max, kv_rows, _128{}, {}}, q, kd, vd);
    *tq = *t.tma_load_q.get_tma_descriptor();
    *tk = *t.tma_load_k.get_tma_descriptor();
    *tv = *t.tma_load_v.get_tma_descriptor();
  }

  struct Work {
    typename Mainloop::Params ml;
    int m_blocks;
    int ks;
  };

  CUTLASS_DEVICE static Work derive(Params const& p) {
    int seqlen_k = p.seq_lens[0];
    int past = seqlen_k - p.tokens;
    int row0 = bulk::first_bulk_row(p.tokens, past, seqlen_k);
    int kmax = p.tokens > 0 ? bulk::bulk_keys(p.tokens - 1, past, seqlen_k) : 0;
    int ks = round_up(ceil_div(kmax, p.splits), int(BulkMask::kTileK));
    int rows = p.tokens - row0;
    BulkMask mask{row0, rows, past, seqlen_k, ks};
    int64_t stride_o = int64_t(p.tokens) * Mainloop::kRowStrideO;
    int64_t stride_lse = int64_t(p.tokens) * Mainloop::kHeads;
    return {{p.scale * float(M_LOG2E), mask, p.o_split + int64_t(row0) * Mainloop::kRowStrideO,
             p.lse_split + int64_t(row0) * Mainloop::kHeads, stride_o, stride_lse},
            kmax > p.max_keys ? 0 : ceil_div(rows, int(kTileM)), ks};
  }

  static dim3 get_block_shape() { return dim3(MaxThreadsPerBlock, 1, 1); }
  static dim3 grid(int max_m_blocks, int splits, int sm_count) { return TileScheduler::grid(max_m_blocks, splits, sm_count); }

  CUTLASS_DEVICE void operator()(Params const& params, char* smem) {
#if (!defined(CUTLASS_ARCH_MMA_SM100A_ENABLED) && !defined(CUTLASS_ARCH_MMA_SM100F_ENABLED) && \
     !defined(CUTLASS_ARCH_MMA_SM103A_ENABLED) && !defined(CUTLASS_ARCH_MMA_SM103F_ENABLED))
    CUTE_INVALID_CONTROL_PATH("bulk_fmha requires sm_100a/sm_103a");
#else
    auto const& tma_q = reinterpret_cast<typename Load::TMA_Q const&>(params.tma_q);
    auto const& tma_k = reinterpret_cast<typename Load::TMA_K const&>(params.tma_k);
    auto const& tma_v = reinterpret_cast<typename Load::TMA_V const&>(params.tma_v);

    Work const work = derive(params);
    ProblemShape const problem_shape{params.tokens, int(kKvRows), _128{}, {}};
    TileScheduler tile_scheduler{work.m_blocks, params.splits};

    int warp_idx = cutlass::canonical_warp_idx_sync();
    auto role = Schedule::warp_idx_to_WarpRole(warp_idx);
    uint32_t lane_predicate = cute::elect_one_sync();

    if (role == WarpRole::Load && lane_predicate) {
      Load::prefetch_tma_descriptors(tma_q, tma_k, tma_v);
    }

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem);

    typename Mainloop::PipelineQ::Params pipeline_load_q_params;
    if (role == WarpRole::Load) pipeline_load_q_params.role = Mainloop::PipelineQ::ThreadCategory::Producer;
    if (role == WarpRole::MMA) pipeline_load_q_params.role = Mainloop::PipelineQ::ThreadCategory::Consumer;
    pipeline_load_q_params.is_leader = lane_predicate && (role == WarpRole::Load);
    pipeline_load_q_params.transaction_bytes = Mainloop::TransactionBytesLoadQ;
    typename Mainloop::PipelineQ pipeline_load_q(shared_storage.pipelines.load_q, pipeline_load_q_params,
                                                 ClusterShape{}, cute::true_type{}, cute::false_type{});

    typename Mainloop::PipelineKV::Params pipeline_load_kv_params;
    if (role == WarpRole::Load) pipeline_load_kv_params.role = Mainloop::PipelineKV::ThreadCategory::Producer;
    if (role == WarpRole::MMA) pipeline_load_kv_params.role = Mainloop::PipelineKV::ThreadCategory::Consumer;
    pipeline_load_kv_params.is_leader = lane_predicate && (role == WarpRole::Load);
    pipeline_load_kv_params.transaction_bytes = Mainloop::TransactionBytesLoadK;
    typename Mainloop::PipelineKV pipeline_load_kv(shared_storage.pipelines.load_kv, pipeline_load_kv_params,
                                                   ClusterShape{}, cute::true_type{}, cute::false_type{});

    typename Mainloop::PipelineS::Params pipeline_mma_s0_params;
    if (role == WarpRole::MMA) pipeline_mma_s0_params.role = Mainloop::PipelineS::ThreadCategory::Producer;
    if (role == WarpRole::Softmax0) pipeline_mma_s0_params.role = Mainloop::PipelineS::ThreadCategory::Consumer;
    pipeline_mma_s0_params.consumer_arv_count = NumWarpsSoftmax * cutlass::NumThreadsPerWarp;
    typename Mainloop::PipelineS pipeline_mma_s0(shared_storage.pipelines.mma_s0, pipeline_mma_s0_params,
                                                 ClusterShape{}, cute::true_type{}, cute::false_type{});

    typename Mainloop::PipelineS::Params pipeline_mma_s1_params;
    if (role == WarpRole::MMA) pipeline_mma_s1_params.role = Mainloop::PipelineS::ThreadCategory::Producer;
    if (role == WarpRole::Softmax1) pipeline_mma_s1_params.role = Mainloop::PipelineS::ThreadCategory::Consumer;
    pipeline_mma_s1_params.consumer_arv_count = NumWarpsSoftmax * cutlass::NumThreadsPerWarp;
    typename Mainloop::PipelineS pipeline_mma_s1(shared_storage.pipelines.mma_s1, pipeline_mma_s1_params,
                                                 ClusterShape{}, cute::true_type{}, cute::false_type{});

    typename Mainloop::PipelineC::Params pipeline_s0_corr_params;
    if (role == WarpRole::Softmax0) pipeline_s0_corr_params.role = Mainloop::PipelineC::ThreadCategory::Producer;
    if (role == WarpRole::Correction) pipeline_s0_corr_params.role = Mainloop::PipelineC::ThreadCategory::Consumer;
    pipeline_s0_corr_params.producer_arv_count = NumWarpsSoftmax * cutlass::NumThreadsPerWarp;
    pipeline_s0_corr_params.consumer_arv_count = NumWarpsCorrection * cutlass::NumThreadsPerWarp;
    typename Mainloop::PipelineC pipeline_s0_corr(shared_storage.pipelines.s0_corr, pipeline_s0_corr_params,
                                                  cute::true_type{});

    typename Mainloop::PipelineC::Params pipeline_s1_corr_params;
    if (role == WarpRole::Softmax1) pipeline_s1_corr_params.role = Mainloop::PipelineC::ThreadCategory::Producer;
    if (role == WarpRole::Correction) pipeline_s1_corr_params.role = Mainloop::PipelineC::ThreadCategory::Consumer;
    pipeline_s1_corr_params.producer_arv_count = NumWarpsSoftmax * cutlass::NumThreadsPerWarp;
    pipeline_s1_corr_params.consumer_arv_count = NumWarpsCorrection * cutlass::NumThreadsPerWarp;
    typename Mainloop::PipelineC pipeline_s1_corr(shared_storage.pipelines.s1_corr, pipeline_s1_corr_params,
                                                  cute::true_type{});

    typename Mainloop::PipelineO::Params pipeline_mma_corr_params;
    if (role == WarpRole::MMA) pipeline_mma_corr_params.role = Mainloop::PipelineO::ThreadCategory::Producer;
    if (role == WarpRole::Correction) pipeline_mma_corr_params.role = Mainloop::PipelineO::ThreadCategory::Consumer;
    pipeline_mma_corr_params.consumer_arv_count = NumWarpsCorrection * cutlass::NumThreadsPerWarp;
    typename Mainloop::PipelineO pipeline_mma_corr(shared_storage.pipelines.mma_corr, pipeline_mma_corr_params,
                                                   ClusterShape{}, cute::true_type{}, cute::false_type{});

    typename Mainloop::OrderBarrierSoftmax::Params params_order_s01;
    params_order_s01.group_id = role == WarpRole::Softmax1 ? 1 : 0;
    params_order_s01.group_size = NumWarpsSoftmax * cutlass::NumThreadsPerWarp;
    typename Mainloop::OrderBarrierSoftmax order_s01(shared_storage.pipelines.order_s01, params_order_s01);

    TmemAllocator tmem_allocator;

    __syncthreads();

    pipeline_load_q.init_masks(ClusterShape{});
    pipeline_load_kv.init_masks(ClusterShape{});
    pipeline_mma_s0.init_masks(ClusterShape{});
    pipeline_mma_s1.init_masks(ClusterShape{});
    pipeline_mma_corr.init_masks(ClusterShape{});

    typename Mainloop::PipelineQ::PipelineState pipeline_load_q_consumer_state;
    typename Mainloop::PipelineQ::PipelineState pipeline_load_q_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineQ>();
    typename Mainloop::PipelineKV::PipelineState pipeline_load_kv_consumer_state;
    typename Mainloop::PipelineKV::PipelineState pipeline_load_kv_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineKV>();
    typename Mainloop::PipelineS::PipelineState pipeline_mma_s0_consumer_state;
    typename Mainloop::PipelineS::PipelineState pipeline_mma_s0_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineS>();
    typename Mainloop::PipelineS::PipelineState pipeline_mma_s1_consumer_state;
    typename Mainloop::PipelineS::PipelineState pipeline_mma_s1_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineS>();
    typename Mainloop::PipelineC::PipelineState pipeline_s0_corr_consumer_state;
    typename Mainloop::PipelineC::PipelineState pipeline_s0_corr_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineC>();
    typename Mainloop::PipelineC::PipelineState pipeline_s1_corr_consumer_state;
    typename Mainloop::PipelineC::PipelineState pipeline_s1_corr_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineC>();
    typename Mainloop::PipelineO::PipelineState pipeline_mma_corr_consumer_state;
    typename Mainloop::PipelineO::PipelineState pipeline_mma_corr_producer_state =
        cutlass::make_producer_start_state<typename Mainloop::PipelineO>();

    Mainloop mainloop;
    auto const& ml = work.ml;

    if (role == WarpRole::Softmax0 || role == WarpRole::Softmax1) {
      warpgroup_reg_set<Schedule::NumRegsSoftmax>();
      bool is_softmax_0 = role == WarpRole::Softmax0;
      CUTLASS_PRAGMA_NO_UNROLL
      for (; tile_scheduler.is_valid(); ++tile_scheduler) {
        auto blk_coord = tile_scheduler.get_block_coord();
        int trip = ml.mask.trip_count(blk_coord);
        if (trip <= 0) continue;
        mainloop.softmax(is_softmax_0 ? 0 : 1, blk_coord, trip, ml,
                         is_softmax_0 ? pipeline_mma_s0 : pipeline_mma_s1,
                         is_softmax_0 ? pipeline_mma_s0_consumer_state : pipeline_mma_s1_consumer_state,
                         is_softmax_0 ? pipeline_s0_corr : pipeline_s1_corr,
                         is_softmax_0 ? pipeline_s0_corr_producer_state : pipeline_s1_corr_producer_state, order_s01);
      }
    } else if (role == WarpRole::Correction) {
      cutlass::arch::warpgroup_reg_dealloc<Schedule::NumRegsCorrection>();
      bool has_valid = false;
      CUTLASS_PRAGMA_NO_UNROLL
      for (; tile_scheduler.is_valid(); ++tile_scheduler) {
        auto blk_coord = tile_scheduler.get_block_coord();
        int trip = ml.mask.trip_count(blk_coord);
        if (trip <= 0) {
          mainloop.correction_empty(blk_coord, ml);
          continue;
        }
        has_valid = true;
        mainloop.correction(blk_coord, trip, ml, pipeline_s0_corr, pipeline_s0_corr_consumer_state, pipeline_s1_corr,
                            pipeline_s1_corr_consumer_state, pipeline_mma_corr, pipeline_mma_corr_consumer_state);
      }
      cutlass::arch::NamedBarrier::sync(NumWarpsCorrection * cutlass::NumThreadsPerWarp,
                                        cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
      if (has_valid && warp_idx == 2 * NumWarpsSoftmax) {
        tmem_allocator.free(shared_storage.tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);
      }
    } else if (role == WarpRole::MMA) {
      warpgroup_reg_set<Schedule::NumRegsOther>();
      bool allocated = false;
      CUTLASS_PRAGMA_NO_UNROLL
      for (; tile_scheduler.is_valid(); ++tile_scheduler) {
        auto blk_coord = tile_scheduler.get_block_coord();
        int trip = ml.mask.trip_count(blk_coord);
        if (trip <= 0) continue;
        if (!allocated) {
          tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
          __syncwarp();
          allocated = true;
        }
        mainloop.mma(trip, shared_storage.mainloop, pipeline_load_q, pipeline_load_q_consumer_state,
                     pipeline_load_kv, pipeline_load_kv_consumer_state, pipeline_mma_s0, pipeline_mma_s0_producer_state,
                     pipeline_mma_s1, pipeline_mma_s1_producer_state, pipeline_mma_corr,
                     pipeline_mma_corr_producer_state);
      }
    } else if (role == WarpRole::Load) {
      warpgroup_reg_set<Schedule::NumRegsOther>();
      CUTLASS_PRAGMA_NO_UNROLL
      for (; tile_scheduler.is_valid(); ++tile_scheduler) {
        auto blk_coord = tile_scheduler.get_block_coord();
        int trip = ml.mask.trip_count(blk_coord);
        if (trip <= 0) continue;
        int q_blk = ml.mask.row0 / BulkMask::kRowsPerStage + get<0>(blk_coord) * BulkMask::kStages;
        int k_blk0 = get<2, 1>(blk_coord) * (work.ks / BulkMask::kTileK);
        mainloop.load(problem_shape, tma_q, tma_k, tma_v, q_blk, get<2, 0>(blk_coord), k_blk0, trip,
                      shared_storage.mainloop, pipeline_load_q, pipeline_load_q_producer_state, pipeline_load_kv,
                      pipeline_load_kv_producer_state);
      }
    } else {
      warpgroup_reg_set<Schedule::NumRegsOther>();
    }
#endif
  }
};

}  // namespace bulk_fmha
