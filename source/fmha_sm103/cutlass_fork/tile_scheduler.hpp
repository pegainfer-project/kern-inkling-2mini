#pragma once

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "../bulk_contract.cuh"

namespace bulk_fmha {

using namespace cute;

// grid = (>= m_blocks, 24, >= splits); out-of-range CTAs exit.
struct IndividualTileScheduler {
  bool valid_;

  CUTLASS_DEVICE IndividualTileScheduler(int m_blocks, int splits)
      : valid_(int(blockIdx.x) < m_blocks && int(blockIdx.z) < splits) {}

  static dim3 grid(int max_m_blocks, int splits, int /*sm_count*/) { return dim3(max_m_blocks, bulk::kHeads, splits); }

  CUTLASS_DEVICE bool is_valid() const { return valid_; }

  CUTLASS_DEVICE auto get_block_coord() const {
    return make_coord(int(blockIdx.x), _0{}, make_coord(int(blockIdx.y), int(blockIdx.z)));
  }

  CUTLASS_DEVICE IndividualTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

// Fixed grid of CTAs striding over tiles ordered q-block fastest, then head, split slowest.
struct PersistentTileScheduler {
  int block_idx;
  int m_blocks;
  int num_blocks;

  CUTLASS_DEVICE PersistentTileScheduler(int m_blocks_, int splits)
      : block_idx(blockIdx.x), m_blocks(m_blocks_), num_blocks(m_blocks_ * bulk::kHeads * splits) {}

  static dim3 grid(int /*max_m_blocks*/, int /*splits*/, int sm_count) { return dim3(sm_count, 1, 1); }

  CUTLASS_DEVICE bool is_valid() const { return block_idx < num_blocks; }

  CUTLASS_DEVICE auto get_block_coord() const {
    int m = block_idx % m_blocks;
    int rest = block_idx / m_blocks;
    return make_coord(m, _0{}, make_coord(rest % bulk::kHeads, rest / bulk::kHeads));
  }

  CUTLASS_DEVICE PersistentTileScheduler& operator++() {
    block_idx += gridDim.x;
    return *this;
  }
};

}  // namespace bulk_fmha
