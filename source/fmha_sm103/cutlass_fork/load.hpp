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
// Forked from CUTLASS examples/77_blackwell_fmha/collective/sm100_fmha_load_tma_warpspecialized.hpp:
// stateful BulkMask trip count, no varlen.
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cute/tensor.hpp"

#include "fmha_common.hpp"
#include "mask.hpp"

namespace bulk_fmha {

using namespace cute;

template <class Element, class StrideQ, class StrideK, class StrideV, class CollectiveMmaQK, class CollectiveMmaPV,
          class SmemLayoutQ, class SmemLayoutK, class SmemLayoutV, class TensorStorage, class PipelineQ,
          class PipelineKV, class TileShape>
struct LoadTma {
  using TileShapeQK = typename CollectiveMmaQK::TileShape;
  using TileShapePV = typename CollectiveMmaPV::TileShape;

  using TMA_Q = typename CollectiveMmaQK::Params::TMA_A;
  using TMA_K = typename CollectiveMmaQK::Params::TMA_B;
  using TMA_V = typename CollectiveMmaPV::Params::TMA_B;

  struct Params {
    TMA_Q tma_load_q;
    TMA_K tma_load_k;
    TMA_V tma_load_v;
  };

  template <class ProblemShape>
  static Params make(ProblemShape const& problem_shape, const Element* q, const Element* k, const Element* v) {
    auto params_qk = CollectiveMmaQK::to_underlying_arguments(
        problem_shape, typename CollectiveMmaQK::Arguments{q, StrideQ{}, k, StrideK{}}, nullptr);
    auto params_pv = CollectiveMmaPV::to_underlying_arguments(
        select<0, 2, 1, 3>(problem_shape),
        typename CollectiveMmaPV::Arguments{k, StrideK{}, v, select<1, 0, 2>(StrideV{})}, nullptr);
    return Params{params_qk.tma_load_a, params_qk.tma_load_b, params_pv.tma_load_b};
  }

  CUTLASS_DEVICE static void prefetch_tma_descriptors(TMA_Q const& q, TMA_K const& k, TMA_V const& v) {
    cute::prefetch_tma_descriptor(q.get_tma_descriptor());
    cute::prefetch_tma_descriptor(k.get_tma_descriptor());
    cute::prefetch_tma_descriptor(v.get_tma_descriptor());
  }

  // q_blk: 128-row Q block of the first softmax stage; k_blk0: first 128-key block of the split.
  template <class ProblemShape>
  CUTLASS_DEVICE void load(ProblemShape const& problem_shape, TMA_Q const& tma_q, TMA_K const& tma_k,
                           TMA_V const& tma_v, int q_blk, int head, int k_blk0, int trip_count, TensorStorage& storage, PipelineQ& pipeline_q,
                           typename PipelineQ::PipelineState& pipeline_q_producer_state, PipelineKV& pipeline_kv,
                           typename PipelineKV::PipelineState& pipeline_kv_producer_state) {
    using X = Underscore;

    ThrMMA mma_qk = typename CollectiveMmaQK::TiledMma{}.get_slice(0);
    Tensor mQ_qdl = tma_q.get_tma_tensor(select<0, 2, 3>(problem_shape));
    Tensor gQ_qdl = local_tile(mQ_qdl, TileShapeQK{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor tSgQ_qdl = mma_qk.partition_A(gQ_qdl);
    Tensor sQ = make_tensor(make_smem_ptr(storage.smem_q.data()), SmemLayoutQ{});
    auto part_q =
        tma_partition(tma_q, _0{}, make_layout(_1{}), group_modes<0, 3>(sQ), group_modes<0, 3>(tSgQ_qdl));
    Tensor tQgQ_qdl = get<0>(part_q);
    Tensor tQsQ = get<1>(part_q);
    Tensor tQgQ = tQgQ_qdl(_, _, _0{}, head);

    Tensor mK_kdl = tma_k.get_tma_tensor(select<1, 2, 3>(problem_shape));
    Tensor gK_kdl = local_tile(mK_kdl, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});
    Tensor tSgK_kdl = mma_qk.partition_B(gK_kdl);
    Tensor sK = make_tensor(make_smem_ptr(storage.smem_k.data()), SmemLayoutK{});
    auto part_k =
        tma_partition(tma_k, _0{}, make_layout(_1{}), group_modes<0, 3>(sK), group_modes<0, 3>(tSgK_kdl));
    Tensor tKgK_kdl = get<0>(part_k);
    Tensor tKsK = get<1>(part_k);
    Tensor tKgK = tKgK_kdl(_, _, _0{}, head);

    ThrMMA mma_pv = typename CollectiveMmaPV::TiledMma{}.get_slice(0);
    Tensor mV_dkl = tma_v.get_tma_tensor(select<2, 1, 3>(problem_shape));
    Tensor gV_dkl = local_tile(mV_dkl, TileShapePV{}, make_coord(_, _, _), Step<X, _1, _1>{});
    Tensor tOgV_dkl = mma_pv.partition_B(gV_dkl);
    Tensor sV = make_tensor(make_smem_ptr(storage.smem_v.data()), SmemLayoutV{});
    auto part_v =
        tma_partition(tma_v, _0{}, make_layout(_1{}), group_modes<0, 3>(sV), group_modes<0, 3>(tOgV_dkl));
    Tensor tVgV_dkl = get<0>(part_v);
    Tensor tVsV = get<1>(part_v);
    auto tVgV = tVgV_dkl(_, _0{}, _, head);

    uint32_t lane_predicate = cute::elect_one_sync();

    auto load_q = [&](int q_index) {
      pipeline_q.producer_acquire(pipeline_q_producer_state);
      if (lane_predicate) {
        auto tma_barrier = pipeline_q.producer_get_barrier(pipeline_q_producer_state);
        copy(tma_q.with(*tma_barrier, 0), tQgQ(_, q_index), tQsQ(_, pipeline_q_producer_state.index()));
      }
      ++pipeline_q_producer_state;
    };
    auto load_kv = [&](auto const& tma, auto const& g, auto const& s, int k_index) {
      pipeline_kv.producer_acquire(pipeline_kv_producer_state);
      if (lane_predicate) {
        auto tma_barrier = pipeline_kv.producer_get_barrier(pipeline_kv_producer_state);
        copy(tma.with(*tma_barrier, 0), g(_, k_index), s(_, pipeline_kv_producer_state.index()));
      }
      ++pipeline_kv_producer_state;
    };

    // Q1, K1, Q2, V1, K2, V2, ...
    load_q(q_blk);
    load_kv(tma_k, tKgK, tKsK, k_blk0);
    load_q(q_blk + 1);
    load_kv(tma_v, tVgV, tVsV, k_blk0);
    for (int k_index = k_blk0 + 1; k_index < k_blk0 + trip_count; ++k_index) {
      load_kv(tma_k, tKgK, tKsK, k_index);
      load_kv(tma_v, tVgV, tVsV, k_index);
    }
  }
};

}  // namespace bulk_fmha
