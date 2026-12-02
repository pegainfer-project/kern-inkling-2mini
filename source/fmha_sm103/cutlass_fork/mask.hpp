#pragma once

#include "cute/tensor.hpp"
#include "../bulk_contract.cuh"

namespace bulk_fmha {

using namespace cute;

// Key j (local to split s) of chunk row r is valid iff s * ks + j < bulk_keys(r).
// bulk_keys is constant per 128-row block and rows are offset to a 128-aligned start,
// so each softmax warpgroup (128 rows) sees one key limit.
struct BulkMask {
  int row0;
  int rows;
  int past;
  int seqlen_k;
  int ks;

  static constexpr int kRowsPerStage = 128;
  static constexpr int kStages = 2;
  static constexpr int kTileK = 128;

  CUTE_HOST_DEVICE int limit(int local_row, int split) const {
    int r = row0 + cute::min(local_row, rows - 1);
    return cute::max(cute::min(bulk::bulk_keys(r, past, seqlen_k) - split * ks, ks), 0);
  }

  template <class BlkCoord>
  CUTE_HOST_DEVICE int stage_limit(BlkCoord const& blk, int stage) const {
    return limit(get<0>(blk) * kRowsPerStage * kStages + stage * kRowsPerStage, get<2, 1>(blk));
  }

  template <class BlkCoord>
  CUTE_HOST_DEVICE int trip_count(BlkCoord const& blk) const {
    return (stage_limit(blk, kStages - 1) + kTileK - 1) / kTileK;
  }

  template <class AccQK, class IndexQK>
  CUTE_DEVICE static void apply(AccQK& acc, IndexQK const& idx, int lim) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(acc); i++) {
      if (get<1>(idx(i)) >= lim) acc(i) = -INFINITY;
    }
  }
};

}  // namespace bulk_fmha
