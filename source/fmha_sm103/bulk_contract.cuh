#pragma once
// Contract between the stages of the SM103 tcgen05 full-attention bulk path.
//
// Chunk row r (0 <= r < tokens) sits at position past + r, past = seqlen_k - tokens.
// Its bulk keys are [0, bulk_keys(r)): everything older than the rel-bias window, rounded
// down to a page, with one bound per 128-row block (identical to the SM120 reference).
//
// Stages:
//   1. gather   paged FP8 e4m3 KV (one layer) -> dense bf16 Kd, Vd [S * Ks, 8, 128];
//               rows >= kmax are zero-filled so masked keys never inject NaN.
//   2. fmha     per split s, keys [s*Ks, min((s+1)*Ks, kmax)) restricted to key < bulk_keys(r):
//               O_split [S, tokens, 24, 128] f32 (normalised), Lse_split [S, tokens, 24] f32
//               in log2 domain: log2(sum_k 2^(q.k * scale * log2e)). No keys -> O 0, LSE -inf.
//   3. combine  rows with bulk_keys(r) > 0: lse = log2(sum_s 2^lse_s), O = sum_s 2^(lse_s - lse) O_s
//               -> OBulk [tokens, 24, 128], LseBulk [tokens, 24]. Rows with bulk_keys(r) == 0
//               are left untouched.
#include <cuda_bf16.h>

namespace bulk {

constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kPage = 64;
constexpr int kAlign = 128;
constexpr int kRelExtent = 1024;
constexpr long long kStrideKvBlk = 1179648LL;
constexpr long long kStrideKvHalf = 65536LL;
constexpr long long kStrideKvHead = 8192LL;
constexpr int kMaxKeys = 131072;  // default bulk-key capacity of the dense Kd / Vd scratch

__host__ __device__ inline int bulk_keys(int r, int past, int seqlen_k) {
  const int aligned_pos_lo = past + (r / kAlign) * kAlign;
  const int pages = max(aligned_pos_lo - kRelExtent + 1, 0) / kPage;
  return min(pages, seqlen_k / kPage) * kPage;
}

__host__ __device__ inline int first_bulk_row(int tokens, int past, int seqlen_k) {
  for (int r = 0; r < tokens; r += kAlign)
    if (bulk_keys(r, past, seqlen_k) > 0) return r;
  return tokens;
}

struct Split {
  int kmax;  // bulk_keys(tokens - 1)
  int ks;    // keys per split, multiple of 128
  int s;     // number of splits
};

}  // namespace bulk
