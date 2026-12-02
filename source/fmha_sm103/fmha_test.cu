// Standalone check + timing for the bulk fmha stage (bulk_fmha_sm103.cuh) against a naive fp32 reference.
// usage: fmha_test <tokens> <past> [splits=1,2,3,4] [iters=20] [tokens_max=max(tokens,2048)]
#include "bulk_fmha_sm103.cuh"

#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e = (x);                                                               \
    if (e != cudaSuccess) {                                                            \
      printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e));                 \
      exit(1);                                                                         \
    }                                                                                  \
  } while (0)

using bf16 = __nv_bfloat16;

__device__ inline float hash_normal(uint64_t i, uint64_t seed) {
  auto mix = [](uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
  };
  uint64_t a = mix(i * 2 + seed * 0x9e3779b97f4a7c15ULL), b = mix(i * 2 + 1 + seed * 0x9e3779b97f4a7c15ULL);
  float u1 = ((a >> 40) + 1) * (1.0f / 16777217.0f), u2 = (b >> 40) * (1.0f / 16777216.0f);
  return sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
}

__global__ void fill_q(bf16* q, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    q[i] = __float2bfloat16(hash_normal(i, seed));
}

// FP8 e4m3-dequantised values, |x| <= 4; rows >= kmax zero.
__global__ void fill_kv(bf16* kv, size_t n, size_t n_valid, uint64_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float x = fminf(fmaxf(hash_normal(i, seed), -4.f), 4.f);
    kv[i] = i < n_valid ? __float2bfloat16(float(__nv_fp8_e4m3(x))) : __float2bfloat16(0.f);
  }
}

// One block (4 warps) per (row, head, split); online softmax per warp, merged in smem.
__global__ void ref_fmha(const bf16* q, const bf16* kd, const bf16* vd, float* o, float* lse, int tokens, int past,
                         int seqlen_k, int ks, int row0, float scale) {
  int r = row0 + blockIdx.x, h = blockIdx.y, s = blockIdx.z;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int kv_h = h / 3;
  int lo = s * ks, hi = min((s + 1) * ks, bulk::bulk_keys(r, past, seqlen_k));
  float qv[4];
  for (int d = 0; d < 4; ++d) qv[d] = __bfloat162float(q[(size_t(r) * 24 + h) * 128 + lane * 4 + d]);
  float m = -INFINITY, l = 0.f, acc[4] = {0, 0, 0, 0};
  for (int j = lo + warp; j < hi; j += 4) {
    const bf16* kr = kd + (size_t(j) * 8 + kv_h) * 128 + lane * 4;
    float part = 0.f;
    for (int d = 0; d < 4; ++d) part += qv[d] * __bfloat162float(kr[d]);
    for (int off = 16; off; off >>= 1) part += __shfl_xor_sync(0xffffffff, part, off);
    float sc = part * scale;
    float mn = fmaxf(m, sc);
    float c = expf(m - mn), p = expf(sc - mn);
    const bf16* vr = vd + (size_t(j) * 8 + kv_h) * 128 + lane * 4;
    for (int d = 0; d < 4; ++d) acc[d] = acc[d] * c + p * __bfloat162float(vr[d]);
    l = l * c + p;
    m = mn;
  }
  __shared__ float sm[4], sl[4], sacc[4][128];
  if (lane == 0) sm[warp] = m, sl[warp] = l;
  for (int d = 0; d < 4; ++d) sacc[warp][lane * 4 + d] = acc[d];
  __syncthreads();
  if (warp == 0) {
    float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, A[4] = {0, 0, 0, 0};
    for (int w = 0; w < 4; ++w) {
      float c = sm[w] == -INFINITY ? 0.f : expf(sm[w] - M);
      L += sl[w] * c;
      for (int d = 0; d < 4; ++d) A[d] += sacc[w][lane * 4 + d] * c;
    }
    size_t row = (size_t(s) * tokens + r) * 24 + h;
    for (int d = 0; d < 4; ++d) o[row * 128 + lane * 4 + d] = L > 0 ? A[d] / L : 0.f;
    if (lane == 0) lse[row] = L > 0 ? (M + logf(L)) * float(M_LOG2E) : -INFINITY;
  }
}

static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  for (const char* p = s; *p;) {
    v.push_back(atoi(p));
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  return v;
}

int main(int argc, char** argv) {
  const int tokens = argc > 1 ? atoi(argv[1]) : 2048;
  const int past = argc > 2 ? atoi(argv[2]) : 65536;
  const std::vector<int> split_list = parse_list(argc > 3 ? argv[3] : "1,2,3,4");
  const int iters = argc > 4 ? atoi(argv[4]) : 20;
  const int tokens_max = argc > 5 ? atoi(argv[5]) : std::max(tokens, 2048);
  const int seqlen_k = past + tokens;
  const float scale = 0.08838834764831845f;
  const int kv_rows = bulk::kFmhaKvRows;

  int sm_count = 0;
  CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

  const int kmax = bulk::bulk_keys(tokens - 1, past, seqlen_k);
  const int row0 = bulk::first_bulk_row(tokens, past, seqlen_k);
  double key_sum = 0;
  for (int r = 0; r < tokens; ++r) key_sum += bulk::bulk_keys(r, past, seqlen_k);
  const double flops = 4.0 * key_sum * 24 * 128;
  printf("tokens %d past %d kmax %d row0 %d smem %d params %zu B\n", tokens, past, kmax, row0, bulk::kFmhaSmem,
         sizeof(bulk::FmhaParams));
  if (kmax > kv_rows) {
    printf("kmax exceeds kv_rows\n");
    return 1;
  }

  bf16 *q, *kd, *vd;
  int* seq_lens;
  const size_t qn = size_t(tokens_max) * 24 * 128, kvn = size_t(kv_rows) * 8 * 128;
  CK(cudaMalloc(&q, qn * 2));
  CK(cudaMalloc(&kd, kvn * 2));
  CK(cudaMalloc(&vd, kvn * 2));
  CK(cudaMalloc(&seq_lens, 4));
  CK(cudaMemcpy(seq_lens, &seqlen_k, 4, cudaMemcpyHostToDevice));
  fill_q<<<4096, 256>>>(q, qn, 1);
  fill_kv<<<8192, 256>>>(kd, kvn, size_t(kmax) * 8 * 128, 2);
  fill_kv<<<8192, 256>>>(vd, kvn, size_t(kmax) * 8 * 128, 3);
  CK(cudaGetLastError());

  const int max_s = *std::max_element(split_list.begin(), split_list.end());
  const size_t on = size_t(max_s) * tokens * 24 * 128, ln = size_t(max_s) * tokens * 24;
  float *o, *lse, *o_ref, *lse_ref;
  CK(cudaMalloc(&o, on * 4));
  CK(cudaMalloc(&lse, ln * 4));
  CK(cudaMalloc(&o_ref, on * 4));
  CK(cudaMalloc(&lse_ref, ln * 4));
  std::vector<float> ho(on), hl(ln), hor(on), hlr(ln);

  bulk::FmhaParams base{};
  bulk::bulk_fmha_encode_tma(q, kd, vd, tokens_max, &base, kv_rows);
  base.seq_lens = seq_lens;
  base.o_split = o;
  base.lse_split = lse;
  base.tokens = tokens;
  base.scale = scale;
  base.max_keys = kv_rows;

  for (int S : split_list) {
    bulk::Split sp = bulk::bulk_split(tokens, seqlen_k, S);
    const size_t son = size_t(S) * tokens * 24 * 128, sln = size_t(S) * tokens * 24;
    if (row0 < tokens) {
      ref_fmha<<<dim3(tokens - row0, 24, S), 128>>>(q, kd, vd, o_ref, lse_ref, tokens, past, seqlen_k, sp.ks, row0,
                                                    scale);
      CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hor.data(), o_ref, son * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hlr.data(), lse_ref, sln * 4, cudaMemcpyDeviceToHost));

    for (int persistent = 0; persistent < 2; ++persistent) {
      bulk::FmhaParams p = base;
      p.splits = S;
#ifdef BULK_FMHA_EXTERN_C_KERNELS
      const void* fn = persistent ? (const void*)bulk_fmha_sm103_persistent : (const void*)bulk_fmha_sm103;
      CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bulk::kFmhaSmem));
      dim3 grid = persistent ? bulk::bulk_fmha_grid<true>(tokens, S, sm_count) : bulk::bulk_fmha_grid<false>(tokens, S, sm_count);
      void* args[] = {&p};
      auto launch = [&] { return cudaLaunchKernel(fn, grid, bulk::kFmhaThreads, args, bulk::kFmhaSmem, 0); };
#else
      auto launch = [&] {
        return persistent ? bulk::bulk_fmha_launch<true>(p, sm_count, 0) : bulk::bulk_fmha_launch<false>(p, sm_count, 0);
      };
#endif
      CK(cudaMemset(o, 0x7f, son * 4));  // sentinel: rows < row0 must stay untouched
      CK(cudaMemset(lse, 0x7f, sln * 4));
      CK(launch());
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(ho.data(), o, son * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hl.data(), lse, sln * 4, cudaMemcpyDeviceToHost));

      double max_do = 0, max_dl = 0, max_o = 0;
      size_t bad = 0, empty_rows = 0;
      for (int s = 0; s < S; ++s)
        for (int r = 0; r < tokens; ++r)
          for (int h = 0; h < 24; ++h) {
            size_t row = (size_t(s) * tokens + r) * 24 + h;
            float L = hl[row];
            uint32_t bits;
            memcpy(&bits, &L, 4);
            if (r < row0) {
              bad += bits != 0x7f7f7f7fu;
              continue;
            }
            float Lr = hlr[row];
            if (std::isinf(Lr) || std::isinf(L)) {
              bad += !(std::isinf(Lr) && std::isinf(L) && L < 0 && Lr < 0);
              empty_rows += std::isinf(Lr);
            } else {
              max_dl = std::max(max_dl, (double)fabsf(L - Lr));
            }
            for (int d = 0; d < 128; ++d) {
              float a = ho[row * 128 + d], b = hor[row * 128 + d];
              if (!std::isfinite(a)) ++bad;
              max_do = std::max(max_do, (double)fabsf(a - b));
              max_o = std::max(max_o, (double)fabsf(b));
            }
          }

      cudaEvent_t e0, e1;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      CK(launch());
      cudaEventRecord(e0);
      for (int i = 0; i < iters; ++i) launch();
      cudaEventRecord(e1);
      CK(cudaEventSynchronize(e1));
      CK(cudaGetLastError());
      float ms;
      cudaEventElapsedTime(&ms, e0, e1);
      ms /= iters;
      int tiles = bulk::ceil_div_int(tokens - row0, bulk::kFmhaTileRows) * 24 * S;
      printf("S %d ks %6d tiles %4d %-10s  %8.4f ms  %7.1f TFLOPS  max|dO| %.3g (|O|max %.3g)  max|dLSE| %.3g  "
             "empty-rows %zu  bad %zu\n",
             S, sp.ks, tiles, persistent ? "persistent" : "individual", ms, flops / ms / 1e9, max_do, max_o, max_dl,
             empty_rows, bad);
    }
  }
  return 0;
}
