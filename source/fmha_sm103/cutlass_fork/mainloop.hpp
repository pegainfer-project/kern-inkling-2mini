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
// Forked from CUTLASS examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:
// ThreadShape fixed to (2,1,1); stateful BulkMask (per-warpgroup key limit, zero-trip tiles);
// rows without keys give O 0 / LSE -inf; LSE in log2 domain; normalised f32 O written straight
// from the correction warpgroup to global memory (no smem O / TMA store / epilogue warp).
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/arch/memory_sm80.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cute/arch/simd_sm100.hpp"
#include "cute/tensor.hpp"
#include "cute/layout.hpp"

#include "fmha_common.hpp"
#include "mask.hpp"
#include "load.hpp"

namespace bulk_fmha {

using namespace cute;

template <class Element_, class ElementQK_, class ElementPV_, class TileShape_, class StrideQ_, class StrideK_,
          class StrideV_, int StageCountKV_ = 3>
struct MainloopTma {
  using Element = Element_;
  using ElementQK = ElementQK_;
  using ElementPV = ElementPV_;
  using TileShape = TileShape_;
  using StrideQ = StrideQ_;
  using StrideK = StrideK_;
  using StrideV = StrideV_;
  using ThreadShape = Shape<_2, _1, _1>;

  static constexpr int StageCountQ = 2;
  static constexpr int StageCountKV = StageCountKV_;

  using ClusterShape = Shape<_1, _1, _1>;

  static const int Alignment = 128 / sizeof_bits_v<Element>;

  using TileShapeQK = decltype(shape_div(TileShape{}, ThreadShape{}));
  using TileShapePV = decltype(select<0, 2, 1>(TileShapeQK{}));

  static_assert(get<0>(TileShapeQK{}) == BulkMask::kRowsPerStage && get<1>(TileShapeQK{}) == BulkMask::kTileK);

  using CollectiveMmaQK = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Element, StrideQ, Alignment, Element, StrideK, Alignment,
      ElementQK, TileShapeQK, ClusterShape, cutlass::gemm::collective::StageCount<3>,
      cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>::CollectiveOp;

  using CollectiveMmaPV = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Element, StrideK, Alignment, Element,
      decltype(select<1, 0, 2>(StrideV{})), Alignment, ElementPV, TileShapePV, ClusterShape,
      cutlass::gemm::collective::StageCount<3>, cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>::CollectiveOp;

  using SmemLayoutQ = decltype(unstageSmemLayout(typename CollectiveMmaQK::SmemLayoutA{}, Int<StageCountQ>{}));
  using SmemLayoutK = decltype(unstageSmemLayout(typename CollectiveMmaQK::SmemLayoutB{}, Int<StageCountKV>{}));
  using SmemLayoutV = decltype(unstageSmemLayout(typename CollectiveMmaPV::SmemLayoutB{}, Int<StageCountKV>{}));

  struct TensorStorage {
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    union {
      cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
      cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
    };
  };

  enum class TmemAllocation : uint32_t {
    kSizeS = 128,
    kSizeO = 128,
    kSizeP = 32,
    S0 = 0,
    S1 = S0 + kSizeS,
    V0 = S0,
    V1 = S1,
    P0 = S0 + kSizeP,
    P1 = S1 + kSizeP,
    O0 = S1 + kSizeS,
    O1 = O0 + kSizeO,
    kEnd = O1 + kSizeO
  };

  enum : int { kIdxOldRowMax = 0, kIdxNewRowMax = 1, kIdxFinalRowSum = 0, kIdxFinalRowMax = 1 };

#ifndef BULK_FMHA_RESCALE_THRESHOLD
#define BULK_FMHA_RESCALE_THRESHOLD 8.0f
#endif
  static constexpr float kRescaleThreshold = BULK_FMHA_RESCALE_THRESHOLD;

  using PipelineQ = cutlass::PipelineTmaUmmaAsync<StageCountQ, typename CollectiveMmaQK::AtomThrShapeMNK>;
  using PipelineKV = cutlass::PipelineTmaUmmaAsync<StageCountKV, typename CollectiveMmaQK::AtomThrShapeMNK>;
  using PipelineS = cutlass::PipelineUmmaAsync<1>;
  using PipelineC = cutlass::PipelineAsync<1>;
  using PipelineO = cutlass::PipelineUmmaAsync<2>;
  using OrderBarrierSoftmax = cutlass::OrderedSequenceBarrier<1, 2>;

  static const int TransactionBytesLoadQ =
      cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutQ{})) * cute::sizeof_bits_v<Element>);
  static const int TransactionBytesLoadK =
      cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutK{})) * cute::sizeof_bits_v<Element>);
  static const int TransactionBytesLoadV =
      cutlass::bits_to_bytes(cosize(take<0, 3>(SmemLayoutV{})) * cute::sizeof_bits_v<Element>);
  static_assert(TransactionBytesLoadK == TransactionBytesLoadV, "K and V smem layouts must be of equal size");

  using Load = LoadTma<Element, StrideQ, StrideK, StrideV, CollectiveMmaQK, CollectiveMmaPV, SmemLayoutQ, SmemLayoutK,
                       SmemLayoutV, TensorStorage, PipelineQ, PipelineKV, TileShape>;

  // O_split [S][tokens][H][D] f32, Lse_split [S][tokens][H] f32; pointers already offset to row0.
  static constexpr int kHeads = bulk::kHeads;
  static constexpr int kRowStrideO = kHeads * get<2>(TileShape{});

  // Per-CTA state derived on device from SeqLens / tokens.
  struct Params {
    float scale_softmax_log2;
    BulkMask mask;
    float* ptr_O;
    float* ptr_LSE;
    int64_t split_stride_O;
    int64_t split_stride_LSE;
  };

  template <class ProblemShape>
  CUTLASS_DEVICE void load(ProblemShape const& problem_shape, typename Load::TMA_Q const& tma_q,
                           typename Load::TMA_K const& tma_k, typename Load::TMA_V const& tma_v, int q_blk, int head,
                           int k_blk0, int trip_count, TensorStorage& storage, PipelineQ& pipeline_q,
                           typename PipelineQ::PipelineState& pipeline_q_producer_state, PipelineKV& pipeline_kv,
                           typename PipelineKV::PipelineState& pipeline_kv_producer_state) {
    Load{}.load(problem_shape, tma_q, tma_k, tma_v, q_blk, head, k_blk0, trip_count, storage, pipeline_q,
                pipeline_q_producer_state, pipeline_kv, pipeline_kv_producer_state);
  }

  CUTLASS_DEVICE void mma(int trip_count, TensorStorage& storage, PipelineQ& pipeline_q,
                          typename PipelineQ::PipelineState& pipeline_q_consumer_state, PipelineKV& pipeline_kv,
                          typename PipelineKV::PipelineState& pipeline_kv_consumer_state, PipelineS& pipeline_s0,
                          typename PipelineS::PipelineState& pipeline_s0_producer_state, PipelineS& pipeline_s1,
                          typename PipelineS::PipelineState& pipeline_s1_producer_state, PipelineO& pipeline_corr,
                          typename PipelineO::PipelineState& pipeline_corr_producer_state) {
    auto pipeline_q_release_state = pipeline_q_consumer_state;
    auto pipeline_kv_release_state = pipeline_kv_consumer_state;

    typename CollectiveMmaQK::TiledMma mma_qk;
    ThrMMA thr_mma_qk = mma_qk.get_slice(0);

    typename CollectiveMmaPV::TiledMma mma_pv;
    TiledMMA mma_pv_ts = to_tiled_mma_sm100_ts(mma_pv);
    ThrMMA thr_mma_pv = mma_pv_ts.get_slice(0);

    Tensor sQ = make_tensor(make_smem_ptr(storage.smem_q.data()), SmemLayoutQ{});
    Tensor sK = make_tensor(make_smem_ptr(storage.smem_k.data()), SmemLayoutK{});
    Tensor sV = make_tensor(make_smem_ptr(storage.smem_v.data()), SmemLayoutV{});

    Tensor tSrQ = thr_mma_qk.make_fragment_A(sQ);
    Tensor tSrK = thr_mma_qk.make_fragment_B(sK);
    Tensor tOrV = thr_mma_pv.make_fragment_B(sV);

    Tensor tStS = partition_fragment_C(mma_qk, select<0, 1>(TileShapeQK{}));
    Tensor tOtO = partition_fragment_C(mma_pv_ts, select<0, 1>(TileShapePV{}));

    Tensor tStS0 = tStS;
    tStS0.data() = tStS.data().get() + uint32_t(TmemAllocation::S0);
    Tensor tStS1 = tStS;
    tStS1.data() = tStS.data().get() + uint32_t(TmemAllocation::S1);

    Tensor tOtO0 = tOtO;
    tOtO0.data() = tOtO.data().get() + uint32_t(TmemAllocation::O0);
    Tensor tOtO1 = tOtO;
    tOtO1.data() = tOtO.data().get() + uint32_t(TmemAllocation::O1);

    Tensor sP = make_tensor(make_smem_ptr((Element*)nullptr), typename CollectiveMmaPV::SmemLayoutA{});
    Tensor tOrP = thr_mma_pv.make_fragment_A(sP)(_, _, _, _0{});

    Tensor tOrP0 = tOrP;
    tOrP0.data() = tOrP0.data().get() + uint32_t(TmemAllocation::P0);
    Tensor tOrP1 = tOrP;
    tOrP1.data() = tOrP1.data().get() + uint32_t(TmemAllocation::P1);

    auto wait_kv = [&]() {
      int idx = pipeline_kv_consumer_state.index();
      pipeline_kv.consumer_wait(pipeline_kv_consumer_state);
      ++pipeline_kv_consumer_state;
      return idx;
    };
    auto release_kv = [&]() {
      pipeline_kv.consumer_release(pipeline_kv_release_state);
      ++pipeline_kv_release_state;
    };

    int q_index = pipeline_q_consumer_state.index();
    pipeline_q.consumer_wait(pipeline_q_consumer_state);
    ++pipeline_q_consumer_state;
    Tensor tSrQ0 = tSrQ(_, _, _, q_index);

    int k_index = wait_kv();

    pipeline_s0.producer_acquire(pipeline_s0_producer_state);
    gemm_zero_acc(mma_qk, tSrQ0, tSrK(_, _, _, k_index), tStS0);
    pipeline_s0.producer_commit(pipeline_s0_producer_state);
    ++pipeline_s0_producer_state;

    q_index = pipeline_q_consumer_state.index();
    pipeline_q.consumer_wait(pipeline_q_consumer_state);
    ++pipeline_q_consumer_state;
    Tensor tSrQ1 = tSrQ(_, _, _, q_index);

    pipeline_s1.producer_acquire(pipeline_s1_producer_state);
    gemm_zero_acc(mma_qk, tSrQ1, tSrK(_, _, _, k_index), tStS1);
    pipeline_s1.producer_commit(pipeline_s1_producer_state);
    ++pipeline_s1_producer_state;

    release_kv();

    int v_index = wait_kv();

    pipeline_corr.producer_acquire(pipeline_corr_producer_state);
    pipeline_s0.producer_acquire(pipeline_s0_producer_state);
    gemm_zero_acc(mma_pv_ts, tOrP0, tOrV(_, _, _, v_index), tOtO0);
    pipeline_corr.producer_commit(pipeline_corr_producer_state);
    ++pipeline_corr_producer_state;

    mma_pv_ts.accumulate_ = UMMA::ScaleOut::Zero;

    for (int i = 1; i < trip_count; ++i) {
      k_index = wait_kv();

      gemm_zero_acc(mma_qk, tSrQ0, tSrK(_, _, _, k_index), tStS0);
      pipeline_s0.producer_commit(pipeline_s0_producer_state);
      ++pipeline_s0_producer_state;

      pipeline_corr.producer_acquire(pipeline_corr_producer_state);
      pipeline_s1.producer_acquire(pipeline_s1_producer_state);
      gemm_reset_zero_acc(mma_pv_ts, tOrP1, tOrV(_, _, _, v_index), tOtO1);
      pipeline_corr.producer_commit(pipeline_corr_producer_state);
      ++pipeline_corr_producer_state;

      release_kv();

      gemm_zero_acc(mma_qk, tSrQ1, tSrK(_, _, _, k_index), tStS1);
      pipeline_s1.producer_commit(pipeline_s1_producer_state);
      ++pipeline_s1_producer_state;

      release_kv();

      v_index = wait_kv();

      pipeline_corr.producer_acquire(pipeline_corr_producer_state);
      pipeline_s0.producer_acquire(pipeline_s0_producer_state);
      gemm_reset_zero_acc(mma_pv_ts, tOrP0, tOrV(_, _, _, v_index), tOtO0);
      pipeline_corr.producer_commit(pipeline_corr_producer_state);
      ++pipeline_corr_producer_state;
    }

    pipeline_q.consumer_release(pipeline_q_release_state);
    ++pipeline_q_release_state;
    pipeline_q.consumer_release(pipeline_q_release_state);
    ++pipeline_q_release_state;

    pipeline_corr.producer_acquire(pipeline_corr_producer_state);
    pipeline_s1.producer_acquire(pipeline_s1_producer_state);
    gemm_reset_zero_acc(mma_pv_ts, tOrP1, tOrV(_, _, _, v_index), tOtO1);
    pipeline_corr.producer_commit(pipeline_corr_producer_state);
    ++pipeline_corr_producer_state;

    release_kv();

    pipeline_s0.producer_commit(pipeline_s0_producer_state);
    ++pipeline_s0_producer_state;
    pipeline_s1.producer_commit(pipeline_s1_producer_state);
    ++pipeline_s1_producer_state;
  }

  template <bool need_apply_mask, class CoordTensor>
  CUTLASS_DEVICE void softmax_step(float& row_max, float& row_sum, int stage, bool final_call, int key_limit,
                                   CoordTensor const& cS, Params const& params, PipelineS& pipeline_s,
                                   typename PipelineS::PipelineState& pipeline_s_consumer_state, PipelineC& pipeline_c,
                                   typename PipelineC::PipelineState& pipeline_c_producer_state,
                                   OrderBarrierSoftmax& order_s) {
    Tensor tScS = typename CollectiveMmaQK::TiledMma{}.get_slice(0).partition_C(cS);

    Tensor tStS = partition_fragment_C(typename CollectiveMmaQK::TiledMma{}, select<0, 1>(TileShapeQK{}));
    tStS.data() = uint32_t(stage == 0 ? TmemAllocation::S0 : TmemAllocation::S1);

    Tensor tStS_v = tStS.compose(make_layout(make_shape(_128{}, _2{})));
    tStS_v.data() = uint32_t(stage == 0 ? TmemAllocation::V0 : TmemAllocation::V1);
    Tensor tScS_v = tScS.compose(make_layout(make_shape(_128{}, _2{})));

    auto tilePlikeFP32 = size<1>(TileShapeQK{}) / Int<sizeof(float)>{} * Int<sizeof(Element)>{};
    Tensor tStS_P = tStS.compose(make_layout(make_shape(_128{}, tilePlikeFP32)));
    tStS_P.data() = warp_uniform(uint32_t(stage == 0 ? TmemAllocation::P0 : TmemAllocation::P1));
    Tensor tScS_P = tScS.compose(make_layout(make_shape(_128{}, tilePlikeFP32)));

    using TMEM_LOAD = SM100_TMEM_LOAD_32dp32b32x;
    using TMEM_STORE = SM100_TMEM_STORE_32dp32b32x;
    using TMEM_STORE_V = SM100_TMEM_STORE_32dp32b2x;

    int thread_idx = threadIdx.x % (4 * cutlass::NumThreadsPerWarp);

    auto tiled_tmem_load = make_tmem_copy(TMEM_LOAD{}, tStS);
    auto thr_tmem_load = tiled_tmem_load.get_slice(thread_idx);
    Tensor tTMEM_LOADtS = thr_tmem_load.partition_S(tStS);
    Tensor tTMEM_LOADcS = thr_tmem_load.partition_D(tScS);

    auto tiled_tmem_storev = make_tmem_copy(TMEM_STORE_V{}, tStS_v);
    auto thr_tmem_storev = tiled_tmem_storev.get_slice(thread_idx);
    Tensor tTMEM_STOREVtS = thr_tmem_storev.partition_D(tStS_v);
    Tensor tTMEM_STOREVcS = thr_tmem_storev.partition_S(tScS_v);

    auto tiled_tmem_store = make_tmem_copy(TMEM_STORE{}, tStS_P);
    auto thr_tmem_store = tiled_tmem_store.get_slice(thread_idx);
    Tensor tTMEM_STOREtS_x4 = thr_tmem_store.partition_D(tStS_P);
    tTMEM_STOREtS_x4.data() = warp_uniform(tTMEM_STOREtS_x4.data().get());
    Tensor tTMEM_STOREcS = thr_tmem_store.partition_S(tScS_P);

    pipeline_s.consumer_wait(pipeline_s_consumer_state);

    Tensor tTMEM_LOADrS = make_tensor<ElementQK>(shape(tTMEM_LOADcS));
    copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS);

    if constexpr (need_apply_mask) {
      BulkMask::apply(tTMEM_LOADrS, tTMEM_LOADcS, key_limit);
    }

    ElementQK old_row_max = row_max;
    {
      float row_max_0 = row_max;
      float row_max_1 = row_max;
      float row_max_2 = row_max;
      float row_max_3 = row_max;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(tTMEM_LOADrS); i += 4) {
        row_max_0 = ::fmax(row_max_0, tTMEM_LOADrS(i));
        row_max_1 = ::fmax(row_max_1, tTMEM_LOADrS(i + 1));
        row_max_2 = ::fmax(row_max_2, tTMEM_LOADrS(i + 2));
        row_max_3 = ::fmax(row_max_3, tTMEM_LOADrS(i + 3));
      }
      row_max = ::fmax(::fmax(row_max_0, row_max_1), ::fmax(row_max_2, row_max_3));
    }
    // Lazy rescale: keep the stale max while P stays below 2^kRescaleThreshold (no O correction).
    if (old_row_max != -INFINITY && (row_max - old_row_max) * params.scale_softmax_log2 <= kRescaleThreshold) {
      row_max = old_row_max;
    }

    ElementQK row_max_safe = row_max == -INFINITY ? 0 : row_max;

    Tensor tTMEM_STOREVrS = make_tensor<ElementQK>(shape(tTMEM_STOREVcS));
    tTMEM_STOREVrS(kIdxOldRowMax) = old_row_max;
    tTMEM_STOREVrS(kIdxNewRowMax) = row_max_safe;
    copy(tiled_tmem_storev, tTMEM_STOREVrS, tTMEM_STOREVtS);

    pipeline_c.producer_commit(pipeline_c_producer_state);
    ++pipeline_c_producer_state;

    ElementQK scale = params.scale_softmax_log2;
    ElementQK row_max_scale = row_max_safe * scale;

    float2 scale_fp32x2 = make_float2(scale, scale);
    float2 minus_row_max_scale_fp32x2 = make_float2(-row_max_scale, -row_max_scale);

    Tensor tTMEM_STORErS_x4 = make_tensor<uint32_t>(shape(tTMEM_STOREcS));

    constexpr int kConversionsPerStep = 2;
    Tensor tTMEM_STORErS_x4_e = recast<cutlass::Array<Element, kConversionsPerStep>>(tTMEM_STORErS_x4);
    cutlass::NumericArrayConverter<Element, ElementQK, kConversionsPerStep> convert;

    const int kReleasePipeCount = 10;
    constexpr int kHalfP = size(tTMEM_LOADrS) / size<2>(tTMEM_STORErS_x4);
    CUTE_STATIC_ASSERT_V(size<2>(tTMEM_STORErS_x4) <= _2{});
    CUTE_STATIC_ASSERT_V(size<1>(tTMEM_STORErS_x4) == _1{});

    // Row sum is accumulated while converting so S registers die as P is produced; the first half of P
    // goes to tmem as soon as it is complete.
    float2 sum[4] = {make_float2(0, 0), make_float2(0, 0), make_float2(0, 0), make_float2(0, 0)};

    order_s.wait();

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(tTMEM_LOADrS); i += 2) {
      float2 in = make_float2(tTMEM_LOADrS(i + 0), tTMEM_LOADrS(i + 1));
      float2 out;
      cute::fma(out, scale_fp32x2, in, minus_row_max_scale_fp32x2);
      out.x = ::exp2f(out.x);
      out.y = ::exp2f(out.y);
      cute::add(sum[(i / 2) % 4], sum[(i / 2) % 4], out);

      cutlass::Array<ElementQK, kConversionsPerStep> in_conv;
      in_conv[0] = out.x;
      in_conv[1] = out.y;
      tTMEM_STORErS_x4_e[i / kConversionsPerStep] = convert(in_conv);

      if (i == size(tTMEM_LOADrS) - kReleasePipeCount) {
        order_s.arrive();
      }

      if constexpr (size<2>(tTMEM_STORErS_x4) == _2{}) {
        if (i == kHalfP - 2) {
          copy(tiled_tmem_store, tTMEM_STORErS_x4(_, _, 0), tTMEM_STOREtS_x4(_, _, 0));
        }
      }
    }

    copy(tiled_tmem_store, tTMEM_STORErS_x4(_, _, size<2>(tTMEM_STORErS_x4) - 1),
         tTMEM_STOREtS_x4(_, _, size<2>(tTMEM_STORErS_x4) - 1));

    cutlass::arch::fence_view_async_tmem_store();

    pipeline_s.consumer_release(pipeline_s_consumer_state);
    ++pipeline_s_consumer_state;

    pipeline_c.producer_acquire(pipeline_c_producer_state);

    ElementQK acc_scale = (old_row_max == row_max_safe) ? 1.0f : ::exp2f(scale * (old_row_max - row_max_safe));
    cute::add(sum[0], sum[0], sum[1]);
    cute::add(sum[2], sum[2], sum[3]);
    cute::add(sum[0], sum[0], sum[2]);
    row_sum = row_sum * acc_scale + (sum[0].x + sum[0].y);

    if (final_call) {
      pipeline_s.consumer_wait(pipeline_s_consumer_state);
      Tensor tTMEM_STOREVrS = make_tensor<ElementQK>(shape(tTMEM_STOREVcS));
      tTMEM_STOREVrS(kIdxFinalRowMax) = row_max;
      tTMEM_STOREVrS(kIdxFinalRowSum) = row_sum;
      copy(tiled_tmem_storev, tTMEM_STOREVrS, tTMEM_STOREVtS);
    }
  }

  template <class BlkCoord>
  CUTLASS_DEVICE void softmax(int stage, BlkCoord const& blk_coord, int trip_count, Params const& params,
                              PipelineS& pipeline_s, typename PipelineS::PipelineState& pipeline_s_consumer_state,
                              PipelineC& pipeline_c, typename PipelineC::PipelineState& pipeline_c_producer_state,
                              OrderBarrierSoftmax& order_s) {
    int key_limit = params.mask.stage_limit(blk_coord, stage);
    int unmasked = cute::min(key_limit / int(get<1>(TileShapeQK{})), trip_count);
    int masked = trip_count - unmasked;

    ElementQK row_max = -INFINITY;
    ElementQK row_sum = 0;

    Tensor cS = domain_offset(
        make_coord(get<0>(blk_coord) * get<0>(TileShape{}) + stage * get<0>(TileShapeQK{}), 0),
        make_identity_tensor(select<0, 1>(TileShapeQK{})));

    pipeline_c.producer_acquire(pipeline_c_producer_state);

    CUTLASS_PRAGMA_NO_UNROLL
    for (int i = unmasked; i > 0; --i) {
      softmax_step<false>(row_max, row_sum, stage, i == 1 && masked == 0, key_limit, cS, params, pipeline_s,
                          pipeline_s_consumer_state, pipeline_c, pipeline_c_producer_state, order_s);
      cS.data() = cS.data() + E<1>{} * get<1>(TileShapeQK{});
    }

    CUTLASS_PRAGMA_NO_UNROLL
    for (int i = masked; i > 0; --i) {
      softmax_step<true>(row_max, row_sum, stage, i == 1, key_limit, cS, params, pipeline_s,
                         pipeline_s_consumer_state, pipeline_c, pipeline_c_producer_state, order_s);
      cS.data() = cS.data() + E<1>{} * get<1>(TileShapeQK{});
    }

    pipeline_c.producer_commit(pipeline_c_producer_state);
    ++pipeline_c_producer_state;

    pipeline_c.producer_acquire(pipeline_c_producer_state);
    pipeline_s.consumer_release(pipeline_s_consumer_state);
    ++pipeline_s_consumer_state;
  }

  template <class BlkCoord>
  CUTLASS_DEVICE static auto tile_rows(Params const& params, BlkCoord const& blk_coord, int stage) {
    int thread_idx = threadIdx.x % (4 * cutlass::NumThreadsPerWarp);
    int row = get<0>(blk_coord) * get<0>(TileShape{}) + stage * get<0>(TileShapeQK{}) + thread_idx;
    int head = get<2, 0>(blk_coord);
    int split = get<2, 1>(blk_coord);
    bool valid = row < params.mask.rows;
    float* o = params.ptr_O + split * params.split_stride_O + int64_t(row) * kRowStrideO + head * get<2>(TileShape{});
    float* lse = params.ptr_LSE + split * params.split_stride_LSE + int64_t(row) * kHeads + head;
    return cute::make_tuple(valid, o, lse);
  }

  // Normalise O(stage) from tmem and store this thread's row (tmem lane == row) to global memory.
  CUTLASS_DEVICE void correction_epilogue(float scale, int stage, bool valid, float* o_row) {
    int thread_idx = threadIdx.x % (4 * cutlass::NumThreadsPerWarp);
    constexpr int kCorrectionTileSize = 32;
    using TMEM_LOAD = SM100_TMEM_LOAD_32dp32b32x;

    typename CollectiveMmaPV::TiledMma mma;
    Tensor cO = make_identity_tensor(select<0, 1>(TileShapePV{}));
    Tensor tOtO = partition_fragment_C(mma, select<0, 1>(TileShapePV{}));
    Tensor tOcO = mma.get_slice(0).partition_C(cO);

    Tensor tOtO_i = logical_divide(tOtO, make_layout(make_shape(_128{}, Int<kCorrectionTileSize>{})));
    Tensor tOcO_i = logical_divide(tOcO, make_layout(make_shape(_128{}, Int<kCorrectionTileSize>{})));
    tOtO_i.data() = tOtO_i.data().get() + uint32_t(stage == 0 ? TmemAllocation::O0 : TmemAllocation::O1);

    auto tiled_tmem_load = make_tmem_copy(TMEM_LOAD{}, tOtO_i(make_coord(_, _), _0{}));
    auto thr_tmem_load = tiled_tmem_load.get_slice(thread_idx);
    Tensor tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i(make_coord(_, _), _));
    Tensor tTMEM_LOADcO = thr_tmem_load.partition_D(tOcO_i(make_coord(_, _), _));

    float2 scale_f32x2 = make_float2(scale, scale);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < get<2>(TileShape{}) / kCorrectionTileSize; i++) {
      Tensor tTMEM_LOADcO_i = tTMEM_LOADcO(_, _0{}, _0{}, i);
      Tensor tTMrO = make_tensor<ElementPV>(shape(tTMEM_LOADcO_i));
      copy(tiled_tmem_load, tTMEM_LOADtO(_, _0{}, _0{}, i), tTMrO);

      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size(tTMrO); j += 2) {
        float2 in = make_float2(tTMrO(j), tTMrO(j + 1));
        float2 out;
        cute::mul(out, scale_f32x2, in);
        tTMrO(j) = out.x;
        tTMrO(j + 1) = out.y;
      }

      if (valid) {
        int col0 = get<1>(tTMEM_LOADcO_i(0));
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < size(tTMrO); j += 4) {
          *reinterpret_cast<float4*>(o_row + col0 + j) = make_float4(tTMrO(j), tTMrO(j + 1), tTMrO(j + 2), tTMrO(j + 3));
        }
      }
    }
  }

  CUTLASS_DEVICE void correction_rescale(float scale, uint32_t tmem_O) {
    int thread_idx = threadIdx.x % (4 * cutlass::NumThreadsPerWarp);
    const int kCorrectionTileSize = 16;

    using TMEM_LOAD = SM100_TMEM_LOAD_32dp32b16x;
    using TMEM_STORE = SM100_TMEM_STORE_32dp32b16x;

    typename CollectiveMmaPV::TiledMma mma;
    Tensor cO = make_identity_tensor(select<0, 1>(TileShapePV{}));
    Tensor tOtO = partition_fragment_C(mma, select<0, 1>(TileShapePV{}));
    Tensor tOcO = mma.get_slice(0).partition_C(cO);

    Tensor tOtO_i = tOtO.compose(make_layout(make_shape(_128{}, Int<kCorrectionTileSize>{})));
    Tensor tOcO_i = tOcO.compose(make_layout(make_shape(_128{}, Int<kCorrectionTileSize>{})));
    tOtO_i.data() = tOtO_i.data().get() + tmem_O;

    auto tiled_tmem_load = make_tmem_copy(TMEM_LOAD{}, tOtO_i);
    auto thr_tmem_load = tiled_tmem_load.get_slice(thread_idx);
    auto tiled_tmem_store = make_tmem_copy(TMEM_STORE{}, tOtO_i);
    auto thr_tmem_store = tiled_tmem_store.get_slice(thread_idx);

    Tensor tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i);
    Tensor tTMEM_LOADcO = thr_tmem_load.partition_D(tOcO_i);
    Tensor tTMEM_STOREtO = thr_tmem_store.partition_D(tOtO_i);
    Tensor tTMEM_STOREcO = thr_tmem_store.partition_S(tOcO_i);
    static_assert(shape(tTMEM_STOREcO) == shape(tTMEM_LOADcO));

    float2 scale_f32x2 = make_float2(scale, scale);

    Tensor tTMrO = make_tensor<ElementPV>(make_shape(shape(tTMEM_LOADcO), Int<128 / kCorrectionTileSize>{}));

    auto copy_in = [&](int i) {
      Tensor tTMEM_LOADtO_i = tTMEM_LOADtO;
      tTMEM_LOADtO_i.data() = tTMEM_LOADtO_i.data().get() + uint32_t(i * kCorrectionTileSize);
      Tensor tTMrO_i = tTMrO(_, i).compose(make_layout(shape<0>(tTMrO)));
      copy(tiled_tmem_load, tTMEM_LOADtO_i, tTMrO_i);
    };

    auto copy_out = [&](int i) {
      Tensor tTMEM_STOREtO_i = tTMEM_STOREtO;
      tTMEM_STOREtO_i.data() = tTMEM_STOREtO_i.data().get() + uint32_t(i * kCorrectionTileSize);
      Tensor tTMrO_i = tTMrO(_, i).compose(make_layout(shape<0>(tTMrO)));
      copy(tiled_tmem_store, tTMrO_i, tTMEM_STOREtO_i);
    };

    copy_in(0);

    int count = get<2>(TileShape{}) / kCorrectionTileSize;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < count; i++) {
      if (i != count - 1) {
        copy_in(i + 1);
      }

      Tensor tTMrO_i = tTMrO(_, i).compose(make_layout(shape<0>(tTMrO)));

      if (scale != 1.0f) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < size(tTMrO_i); j += 2) {
          float2 in = make_float2(tTMrO_i(j), tTMrO_i(j + 1));
          float2 out;
          cute::mul(out, scale_f32x2, in);
          tTMrO_i(j) = out.x;
          tTMrO_i(j + 1) = out.y;
        }
      }

      copy_out(i);
    }
  }

  template <class BlkCoord>
  CUTLASS_DEVICE void correction(BlkCoord const& blk_coord, int trip_count, Params const& params,
                                 PipelineC& pipeline_s0_c, typename PipelineC::PipelineState& pipeline_s0_c_consumer_state,
                                 PipelineC& pipeline_s1_c, typename PipelineC::PipelineState& pipeline_s1_c_consumer_state,
                                 PipelineO& pipeline_o, typename PipelineO::PipelineState& pipeline_o_consumer_state) {
    int thread_idx = threadIdx.x % (4 * cutlass::NumThreadsPerWarp);

    Tensor tStS = partition_fragment_C(typename CollectiveMmaQK::TiledMma{}, select<0, 1>(TileShapeQK{}));
    Tensor cS = make_identity_tensor(select<0, 1>(TileShapeQK{}));
    Tensor tScS = typename CollectiveMmaQK::TiledMma{}.get_slice(0).partition_C(cS);

    Tensor tStS_v = tStS.compose(make_layout(make_shape(_128{}, _2{})));
    Tensor tScS_v = tScS.compose(make_layout(make_shape(_128{}, _2{})));

    using TMEM_LOAD_V = SM100_TMEM_LOAD_32dp32b2x;
    auto tiled_tmem_loadv = make_tmem_copy(TMEM_LOAD_V{}, tStS_v);
    auto thr_tmem_loadv = tiled_tmem_loadv.get_slice(thread_idx);

    Tensor tTMEM_LOADVtS = thr_tmem_loadv.partition_S(tStS_v);
    Tensor tTMEM_LOADVcS = thr_tmem_loadv.partition_D(tScS_v);

    Tensor tTMEM_LOADVtS0 = tTMEM_LOADVtS;
    tTMEM_LOADVtS0.data() = tTMEM_LOADVtS0.data().get() + uint32_t(TmemAllocation::V0);
    Tensor tTMEM_LOADVtS1 = tTMEM_LOADVtS;
    tTMEM_LOADVtS1.data() = tTMEM_LOADVtS1.data().get() + uint32_t(TmemAllocation::V1);

    auto rescale_factor = [&](auto const& v) {
      return v(kIdxOldRowMax) == v(kIdxNewRowMax)
                 ? 1.0f
                 : ::exp2f(params.scale_softmax_log2 * (v(kIdxOldRowMax) - v(kIdxNewRowMax)));
    };

    pipeline_s0_c.consumer_wait(pipeline_s0_c_consumer_state);
    pipeline_s0_c.consumer_release(pipeline_s0_c_consumer_state);
    ++pipeline_s0_c_consumer_state;

    pipeline_s1_c.consumer_wait(pipeline_s1_c_consumer_state);

    CUTLASS_PRAGMA_NO_UNROLL
    for (int i = 1; i < trip_count; ++i) {
      pipeline_s0_c.consumer_wait(pipeline_s0_c_consumer_state);

      Tensor tTMEM_LOADVrS = make_tensor<ElementQK>(shape(tTMEM_LOADVcS));
      copy(tiled_tmem_loadv, tTMEM_LOADVtS0, tTMEM_LOADVrS);
      float scale = rescale_factor(tTMEM_LOADVrS);

      pipeline_o.consumer_wait(pipeline_o_consumer_state);
      if (__any_sync(0xFFFFFFFF, scale != 1.0f)) {
        correction_rescale(scale, uint32_t(TmemAllocation::O0));
      }

      pipeline_s1_c.consumer_release(pipeline_s1_c_consumer_state);
      ++pipeline_s1_c_consumer_state;

      cutlass::arch::fence_view_async_tmem_store();

      pipeline_o.consumer_release(pipeline_o_consumer_state);
      ++pipeline_o_consumer_state;

      pipeline_s1_c.consumer_wait(pipeline_s1_c_consumer_state);

      copy(tiled_tmem_loadv, tTMEM_LOADVtS1, tTMEM_LOADVrS);
      scale = rescale_factor(tTMEM_LOADVrS);

      pipeline_o.consumer_wait(pipeline_o_consumer_state);
      if (__any_sync(0xFFFFFFFF, scale != 1.0f)) {
        correction_rescale(scale, uint32_t(TmemAllocation::O1));
      }

      pipeline_s0_c.consumer_release(pipeline_s0_c_consumer_state);
      ++pipeline_s0_c_consumer_state;

      cutlass::arch::fence_view_async_tmem_store();

      pipeline_o.consumer_release(pipeline_o_consumer_state);
      ++pipeline_o_consumer_state;
    }

    pipeline_s1_c.consumer_release(pipeline_s1_c_consumer_state);
    ++pipeline_s1_c_consumer_state;

    auto finish = [&](int stage, PipelineC& pipeline_c, typename PipelineC::PipelineState& state,
                      decltype(tTMEM_LOADVtS0) const& tV) {
      pipeline_c.consumer_wait(state);
      Tensor tTMEM_LOADVrS = make_tensor<ElementQK>(shape(tTMEM_LOADVcS));
      copy(tiled_tmem_loadv, tV, tTMEM_LOADVrS);
      pipeline_c.consumer_release(state);
      ++state;

      float row_sum = tTMEM_LOADVrS(kIdxFinalRowSum);
      float row_max = tTMEM_LOADVrS(kIdxFinalRowMax);
      bool has_keys = row_sum > 0.0f;
      auto [valid, o_row, lse_ptr] = tile_rows(params, blk_coord, stage);

      pipeline_o.consumer_wait(pipeline_o_consumer_state);
      correction_epilogue(has_keys ? 1.0f / row_sum : 0.0f, stage, valid, o_row);
      if (valid) {
        *lse_ptr = has_keys ? ::log2f(row_sum) + params.scale_softmax_log2 * row_max : -INFINITY;
      }
      cutlass::arch::fence_view_async_tmem_load();
      pipeline_o.consumer_release(pipeline_o_consumer_state);
      ++pipeline_o_consumer_state;
    };

    finish(0, pipeline_s0_c, pipeline_s0_c_consumer_state, tTMEM_LOADVtS0);
    finish(1, pipeline_s1_c, pipeline_s1_c_consumer_state, tTMEM_LOADVtS1);
  }

  template <class BlkCoord>
  CUTLASS_DEVICE void correction_empty(BlkCoord const& blk_coord, Params const& params) {
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < 2; ++stage) {
      auto [valid, o_row, lse_ptr] = tile_rows(params, blk_coord, stage);
      if (valid) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < get<2>(TileShape{}); j += 4) {
          *reinterpret_cast<float4*>(o_row + j) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        *lse_ptr = -INFINITY;
      }
    }
  }
};

}  // namespace bulk_fmha
