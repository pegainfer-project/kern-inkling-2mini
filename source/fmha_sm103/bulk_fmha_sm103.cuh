#pragma once
// Stage 2 ("fmha") of the SM103 bulk path: tcgen05/TMEM flash attention forked from CUTLASS example 77.
//
// Kernel parameters are a raw 512-byte, 128-aligned block (bulk_fmha::KernelParams, cutlass_fork/kernel.hpp):
// three prebuilt CUtensorMaps (Q, Kd, Vd; encoded once with fixed dims) + SeqLens pointer + O/LSE
// pointers + tokens / splits / scale / max_keys. past, kmax, first_bulk_row and ks are derived on device:
//   ks = round_up(ceil_div(kmax, S), 128), split s covers keys [s*ks, (s+1)*ks).
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "bulk_contract.cuh"
#include "cutlass_fork/mainloop.hpp"
#include "cutlass_fork/kernel.hpp"
#include "cutlass/device_kernel.h"

namespace bulk {

using StrideQ = cute::tuple<cute::Int<kHeads * kHeadDim>, cute::_1, cute::tuple<cute::_128, cute::_384>>;
using StrideKV = cute::tuple<cute::Int<kKvHeads * kHeadDim>, cute::_1, cute::tuple<cute::_0, cute::_128>>;
using FmhaMainloop = bulk_fmha::MainloopTma<cutlass::bfloat16_t, float, float,
                                            cute::Shape<cute::_256, cute::_128, cute::_128>, StrideQ, StrideKV,
                                            StrideKV>;
template <bool Persistent>
using FmhaKernel = bulk_fmha::FmhaKernel<
    FmhaMainloop,
    std::conditional_t<Persistent, bulk_fmha::PersistentTileScheduler, bulk_fmha::IndividualTileScheduler>>;
using FmhaParams = bulk_fmha::KernelParams;

constexpr int kFmhaTileRows = 256;
constexpr int kFmhaThreads = FmhaKernel<false>::MaxThreadsPerBlock;
constexpr int kFmhaSmem = FmhaKernel<false>::SharedStorageSize;
constexpr int kFmhaKvRows = FmhaKernel<false>::kKvRows;

inline int ceil_div_int(int a, int b) { return (a + b - 1) / b; }

// Same derivation as the kernel; for the combine stage and tests.
inline Split bulk_split(int tokens, int seqlen_k, int splits) {
  int past = seqlen_k - tokens;
  int kmax = tokens > 0 ? bulk_keys(tokens - 1, past, seqlen_k) : 0;
  return {kmax, ceil_div_int(ceil_div_int(kmax, splits), kAlign) * kAlign, splits};
}

// Pick S: minimise wave-quantised makespan (tiles = q_blocks * 24 * S over the SMs) with a ~3%/split
// penalty for shorter tiles and combine traffic. GB300 (152 SMs): 2048 tokens -> 3, 8192 -> 3 (2..5 within 2%).
inline int bulk_pick_splits(int tokens, int sm_count = 152, int max_splits = 8) {
  int q_blocks = ceil_div_int(tokens, kFmhaTileRows);
  auto cost = [&](int s) { return double(ceil_div_int(q_blocks * kHeads * s, sm_count)) / s * (1.0 + 0.03 * s); };
  int best = 1;
  for (int s = 2; s <= max_splits; ++s) best = cost(s) < cost(best) ? s : best;
  return best;
}

inline Split bulk_pick_split(int tokens, int seqlen_k, int sm_count = 152) {
  return bulk_split(tokens, seqlen_k, bulk_pick_splits(tokens, sm_count));
}

// Encode Q [tokens_max, 24, 128], Kd / Vd [kv_rows, 8, 128] (bf16, dense) once; dims are fixed.
inline void bulk_fmha_encode_tma(const __nv_bfloat16* q, const __nv_bfloat16* kd, const __nv_bfloat16* vd,
                                 int tokens_max, FmhaParams* p, int kv_rows = kFmhaKvRows) {
  FmhaKernel<false>::encode_tma(reinterpret_cast<const cutlass::bfloat16_t*>(q),
                                reinterpret_cast<const cutlass::bfloat16_t*>(kd),
                                reinterpret_cast<const cutlass::bfloat16_t*>(vd), tokens_max, kv_rows, &p->tma_q,
                                &p->tma_k, &p->tma_v);
}

template <bool Persistent>
inline const void* bulk_fmha_kernel() {
  return reinterpret_cast<const void*>(&cutlass::device_kernel<FmhaKernel<Persistent>>);
}

template <bool Persistent>
inline dim3 bulk_fmha_grid(int tokens, int splits, int sm_count) {
  return FmhaKernel<Persistent>::grid(ceil_div_int(tokens, kFmhaTileRows), splits, sm_count);
}

template <bool Persistent>
inline cudaError_t bulk_fmha_launch(FmhaParams const& p, int sm_count, cudaStream_t stream) {
  static cudaError_t attr = cudaFuncSetAttribute(bulk_fmha_kernel<Persistent>(),
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kFmhaSmem);
  if (attr != cudaSuccess) return attr;
  dim3 grid = bulk_fmha_grid<Persistent>(p.tokens, p.splits, sm_count);
  cutlass::device_kernel<FmhaKernel<Persistent>><<<grid, kFmhaThreads, kFmhaSmem, stream>>>(p);
  return cudaGetLastError();
}

// Convenience: encode + launch (encodes the tensor maps on every call).
template <bool Persistent = false>
inline cudaError_t bulk_fmha_run(const __nv_bfloat16* q, const __nv_bfloat16* kd, const __nv_bfloat16* vd,
                                 const int* seq_lens, float* o_split, float* lse_split, int tokens, int tokens_max,
                                 int splits, float scale, int sm_count, cudaStream_t stream) {
  FmhaParams p{};
  bulk_fmha_encode_tma(q, kd, vd, tokens_max, &p);
  p.seq_lens = seq_lens;
  p.o_split = o_split;
  p.lse_split = lse_split;
  p.tokens = tokens;
  p.splits = splits;
  p.scale = scale;
  p.max_keys = kMaxKeys;
  return bulk_fmha_launch<Persistent>(p, sm_count, stream);
}

// Host-int adapter with the bulk_pipeline FmhaFn signature: workspace (>= 4 bytes, device) stages seqlen_k;
// split must match bulk_split (the kernel re-derives ks on device). Encodes tensor maps per call.
inline cudaError_t bulk_fmha_run_host(const __nv_bfloat16* q, const __nv_bfloat16* kd, const __nv_bfloat16* vd,
                                      float* o_split, float* lse_split, int tokens, int past, int seqlen_k, Split split,
                                      float scale, void* workspace, cudaStream_t stream) {
  Split derived = bulk_split(tokens, seqlen_k, split.s);
  if (workspace == nullptr || past != seqlen_k - tokens || derived.ks != split.ks || derived.kmax != split.kmax)
    return cudaErrorInvalidValue;
  if (split.kmax == 0) return cudaSuccess;
  int* seq_lens = static_cast<int*>(workspace);
  cudaError_t e = cudaMemcpyAsync(seq_lens, &seqlen_k, sizeof(int), cudaMemcpyHostToDevice, stream);
  if (e != cudaSuccess) return e;
  FmhaParams p{};
  bulk_fmha_encode_tma(q, kd, vd, tokens, &p, split.s * split.ks);
  p.seq_lens = seq_lens;
  p.o_split = o_split;
  p.lse_split = lse_split;
  p.tokens = tokens;
  p.splits = split.s;
  p.scale = scale;
  p.max_keys = kMaxKeys;
  int sm_count = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  return bulk_fmha_launch<false>(p, sm_count, stream);
}

}  // namespace bulk

// Stable symbols for runtimes that load the cubin and launch with the raw 512-byte FmhaParams block:
// block 512 threads, dynamic smem bulk::kFmhaSmem; grid (ceil(tokens/256), 24, S) or (sm_count) persistent.
#ifdef BULK_FMHA_EXTERN_C_KERNELS
namespace cutlass {
extern __shared__ char smem[];
}
extern "C" __global__ void __launch_bounds__(bulk::kFmhaThreads, 1)
    bulk_fmha_sm103(CUTLASS_GRID_CONSTANT bulk::FmhaParams const params) {
  bulk::FmhaKernel<false> op;
  op(params, cutlass::smem);
}
extern "C" __global__ void __launch_bounds__(bulk::kFmhaThreads, 1)
    bulk_fmha_sm103_persistent(CUTLASS_GRID_CONSTANT bulk::FmhaParams const params) {
  bulk::FmhaKernel<true> op;
  op(params, cutlass::smem);
}
#endif
