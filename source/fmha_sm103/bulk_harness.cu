// Standalone check + timing for full-attention prefill bulk kernels against the SM120 reference.
// usage: bulk_harness <past_tokens> [chunk=2048] [iters=20] [splits=1,3,4]
//
// Single-kernel candidates: KERN_BULK_CANDIDATE_LAUNCHES (Launch entries).
// Pipeline candidates (gather -> stage-2 fmha -> combine), run once per split count:
//   KERN_BULK_PIPELINES (Pipe entries: {name, bulk::FmhaFn, workspace_bytes, slow}).
#ifdef KERN_BULK_CANDIDATE
#include KERN_BULK_CANDIDATE
#endif
#include "../rel_attn_full_sm103.cu"
#include "bulk_pipeline.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

struct Launch {
  const char* name;
  const void* fn;
  int rows, threads, smem;
};

struct Pipe {
  const char* name;
  bulk::FmhaFn fmha;
  size_t workspace;
  bool slow;  // time with a single iteration
};

template <class F>
static float time_ms(F&& f, int iters) {
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < iters; ++i) CK(f());
  cudaEventRecord(e1);
  CK(cudaEventSynchronize(e1));
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms / iters;
}

static float run(const Launch& l, const bf16* q, const uint8_t* kv, const int* bt, const int* sl, float* o, float* lse,
                 int tokens, float scale, int iters) {
  CK(cudaFuncSetAttribute(l.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, l.smem));
  dim3 grid((tokens + l.rows - 1) / l.rows, 24, 1), block(l.threads);
  int tw = 16385;
  void* args[] = {(void*)&q, (void*)&kv, (void*)&bt, (void*)&sl, (void*)&o, (void*)&lse, (void*)&tokens, (void*)&tw, (void*)&scale};
  auto launch = [&] { return cudaLaunchKernel(l.fn, grid, block, args, l.smem, 0); };
  CK(launch());
  CK(cudaDeviceSynchronize());
  return time_ms(launch, iters);
}

struct Diff {
  double max_do, max_o, max_dl, mean_do;
  size_t diff_bits, touched;
};

static Diff compare(const std::vector<float>& ho0, const std::vector<float>& hl0, const std::vector<float>& ho1,
                    const std::vector<float>& hl1, int untouched_rows) {
  Diff d{};
  for (size_t i = 0; i < ho0.size(); ++i) {
    const double e = fabsf(ho0[i] - ho1[i]);
    d.max_do = std::max(d.max_do, std::isnan(e) ? INFINITY : e);
    d.mean_do += e;
    d.max_o = std::max(d.max_o, (double)fabsf(ho0[i]));
    d.diff_bits += memcmp(&ho0[i], &ho1[i], 4) != 0;
  }
  d.mean_do /= ho0.size();
  for (size_t i = 0; i < hl0.size(); ++i) {
    if (std::isinf(hl0[i]) && std::isinf(hl1[i]) && (hl0[i] > 0) == (hl1[i] > 0)) continue;
    const double e = fabsf(hl0[i] - hl1[i]);
    d.max_dl = std::max(d.max_dl, std::isnan(e) ? INFINITY : e);
    d.diff_bits += memcmp(&hl0[i], &hl1[i], 4) != 0;
  }
  const size_t on = static_cast<size_t>(untouched_rows) * 24 * 128, ln = static_cast<size_t>(untouched_rows) * 24;
  for (size_t i = 0; i < on; ++i) d.touched += ho1[i] != 0.f || std::signbit(ho1[i]);
  for (size_t i = 0; i < ln; ++i) d.touched += hl1[i] != 0.f || std::signbit(hl1[i]);
  return d;
}

static uint16_t e4m3_to_bf16_bits(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float mag = e == 0 ? ldexpf(m, -9) : ldexpf(8 + m, e - 10);
  const float v = (b & 0x80) ? -mag : mag;
  uint32_t u;
  memcpy(&u, &v, 4);
  return static_cast<uint16_t>(u >> 16);
}

// Dense Kd/Vd vs host-converted paged FP8, plus the zero tail [kmax, S*ks).
static size_t check_gather(const std::vector<uint8_t>& h_kv, const std::vector<int>& h_bt, const bulk::Scratch& scr,
                           bulk::Split sp) {
  const size_t rows = static_cast<size_t>(sp.s) * sp.ks, n = rows * 8 * 128;
  std::vector<uint16_t> kd(n), vd(n);
  CK(cudaMemcpy(kd.data(), scr.kd, n * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vd.data(), scr.vd, n * 2, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t key = 0; key < rows; ++key)
    for (int h = 0; h < 8; ++h)
      for (int d = 0; d < 128; ++d) {
        const size_t i = (key * 8 + h) * 128 + d;
        uint16_t ek = 0, ev = 0;
        if (key < static_cast<size_t>(sp.kmax)) {
          const size_t src = std::max(h_bt[key / 64], 0) * 1179648ull + h * 8192 + (key % 64) * 128 + d;
          ek = e4m3_to_bf16_bits(h_kv[src]);
          ev = e4m3_to_bf16_bits(h_kv[src + 65536]);
        }
        bad += (kd[i] != ek) + (vd[i] != ev);
      }
  return bad;
}

static std::vector<int> parse_splits(const char* s) {
  std::vector<int> out;
  for (const char* p = s; *p;) {
    out.push_back(atoi(p));
    while (*p && *p != ',') ++p;
    if (*p) ++p;
  }
  return out;
}

int main(int argc, char** argv) {
  const int past = argc > 1 ? atoi(argv[1]) : 65536;
  const int tokens = argc > 2 ? atoi(argv[2]) : 2048;
  const int iters = argc > 3 ? atoi(argv[3]) : 20;
  const std::vector<int> splits = parse_splits(argc > 4 ? argv[4] : "1,3,4");
  const int seqlen = past + tokens;
  const int pages = (seqlen + 63) / 64;
  const size_t blk = 1179648;
  std::mt19937 rng(1234);

  std::vector<uint8_t> h_kv(pages * blk);
  std::uniform_int_distribution<int> byte(0, 255);
  for (auto& b : h_kv) {
    int v = byte(rng);
    if ((v & 0x7f) == 0x7f) v &= 0xfe;  // no NaN
    if ((v & 0x78) >= 0x48) v &= 0xc7 | 0x30;  // keep |x| moderate so softmax is not one-hot
    b = static_cast<uint8_t>(v);
  }
  std::vector<int> h_bt(pages);
  for (int i = 0; i < pages; ++i) h_bt[i] = i;
  std::shuffle(h_bt.begin(), h_bt.end(), rng);
  std::vector<bf16> h_q(static_cast<size_t>(tokens) * 24 * 128);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto& x : h_q) x = __float2bfloat16(nd(rng));
  int h_sl = seqlen;

  bf16* q; uint8_t* kv; int* bt; int* sl; float *o0, *l0, *o1, *l1;
  const size_t on = static_cast<size_t>(tokens) * 24 * 128, ln = static_cast<size_t>(tokens) * 24;
  CK(cudaMalloc(&q, h_q.size() * 2));
  CK(cudaMalloc(&kv, h_kv.size()));
  CK(cudaMalloc(&bt, pages * 4));
  CK(cudaMalloc(&sl, 4));
  CK(cudaMalloc(&o0, on * 4)); CK(cudaMalloc(&o1, on * 4));
  CK(cudaMalloc(&l0, ln * 4)); CK(cudaMalloc(&l1, ln * 4));
  CK(cudaMemcpy(q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(kv, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(bt, h_bt.data(), pages * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sl, &h_sl, 4, cudaMemcpyHostToDevice));
  const float scale = 0.08838834764831845f;

  Launch ref{"sm120_m128", (const void*)kern_rel_full_prefill_bulk_bf16_m128_sm120, 128, 256, 49152};
  std::vector<Launch> cands = {
      {"sm103_m128_s3", (const void*)kern_rel_full_bulk_m128_s3_sm103, 128, 256, 81920},
#ifdef KERN_BULK_CANDIDATE_LAUNCHES
      KERN_BULK_CANDIDATE_LAUNCHES
#endif
  };
  std::vector<Pipe> pipes = {
      {"naive", bulk_fmha_naive, 0, true},
      {"naive_bf16p", bulk::fmha_naive<true>, 0, true},
#ifdef KERN_BULK_PIPELINES
      KERN_BULK_PIPELINES
#endif
  };

  // Exact FLOPs of the bulk region (per-128-row-block bound).
  double flops = 0;
  for (int r = 0; r < tokens; ++r) flops += 4.0 * bulk::bulk_keys(r, past, seqlen) * 24 * 128;
  const int row0 = bulk::first_bulk_row(tokens, past, seqlen);
  CK(cudaMemset(o0, 0, on * 4));
  CK(cudaMemset(l0, 0, ln * 4));
  float t0 = run(ref, q, kv, bt, sl, o0, l0, tokens, scale, iters);
  printf("past %d tokens %d  kmax %d  first_bulk_row %d\n", past, tokens, bulk::bulk_keys(tokens - 1, past, seqlen), row0);
  printf("past %d tokens %d  %-16s %8.3f ms  %6.0f TFLOPS\n", past, tokens, ref.name, t0, flops / t0 / 1e9);
  std::vector<float> ho0(on), hl0(ln), ho1(on), hl1(ln);
  CK(cudaMemcpy(ho0.data(), o0, on * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hl0.data(), l0, ln * 4, cudaMemcpyDeviceToHost));

  auto fetch_and_report = [&](const char* name, float t) {
    CK(cudaMemcpy(ho1.data(), o1, on * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hl1.data(), l1, ln * 4, cudaMemcpyDeviceToHost));
    const Diff d = compare(ho0, hl0, ho1, hl1, row0);
    printf("past %d tokens %d  %-16s %8.3f ms  %6.0f TFLOPS  x%.2f  max|dO| %.3g (|O|max %.3g, rel %.2g, mean %.2g)  "
           "max|dLSE| %.3g  differing %zu  touched-nonbulk %zu\n",
           past, tokens, name, t, flops / t / 1e9, t0 / t, d.max_do, d.max_o, d.max_do / d.max_o, d.mean_do, d.max_dl,
           d.diff_bits, d.touched);
  };

  for (auto& c : cands) {
    CK(cudaMemset(o1, 0, on * 4));
    CK(cudaMemset(l1, 0, ln * 4));
    fetch_and_report(c.name, run(c, q, kv, bt, sl, o1, l1, tokens, scale, iters));
  }

  for (const Pipe& p : pipes) {
    for (int s : splits) {
      const bulk::Split sp = bulk::split_for(tokens, seqlen, s);
      void* scratch_base;
      const size_t scratch = bulk_scratch_bytes(tokens, sp, p.workspace);
      CK(cudaMalloc(&scratch_base, scratch));
      const bulk::Scratch scr = bulk::carve_scratch(scratch_base, tokens, sp);
      const int it = p.slow ? 1 : iters;
      CK(cudaMemset(o1, 0, on * 4));
      CK(cudaMemset(l1, 0, ln * 4));
      auto whole = [&] { return bulk_pipeline_run(q, kv, bt, sl, seqlen, o1, l1, tokens, scale, scr, sp, p.fmha, 0); };
      CK(whole());
      CK(cudaDeviceSynchronize());
      const float t = time_ms(whole, it);
      char name[64];
      snprintf(name, sizeof name, "pipe_%s_S%d", p.name, s);
      fetch_and_report(name, t);
      if (sp.kmax == 0) {
        CK(cudaFree(scratch_base));
        continue;
      }
      if (&p == &pipes[0]) {
        const size_t mism = check_gather(h_kv, h_bt, scr, sp);
        printf("    gather bit check (%d keys + %d zero rows): %zu mismatches\n", sp.kmax, sp.s * sp.ks - sp.kmax, mism);
      }
      const float tg = time_ms([&] { return bulk::gather(kv, bt, sl, scr.kd, scr.vd, tokens, s, 0); }, iters);
      const float tf = time_ms([&] {
        return p.fmha(q, scr.kd, scr.vd, scr.o_split, scr.lse_split, tokens, past, seqlen, sp, scale, scr.workspace, 0);
      }, it);
      const float tc = time_ms([&] { return bulk::combine(scr.o_split, scr.lse_split, sl, o1, l1, tokens, s, 0); }, iters);
      const double gbytes = (double)sp.kmax * 8 * 128 * 2 * 3 + (double)(sp.s * sp.ks - sp.kmax) * 8 * 128 * 2 * 2;
      const double cbytes = (double)(tokens - row0) * 24 * (128 * 4 * (sp.s + 1) + 4 * (sp.s + 1));
      printf("    ks %d S %d scratch %.1f MB | gather %.3f ms (%.0f GB/s) | fmha %.3f ms (%.0f TFLOPS) | combine %.3f ms (%.0f GB/s)\n",
             sp.ks, sp.s, scratch / 1e6, tg, gbytes / tg / 1e6, tf, flops / tf / 1e9, tc, cbytes / tc / 1e6);
      CK(cudaFree(scratch_base));
    }
  }
  return 0;
}
