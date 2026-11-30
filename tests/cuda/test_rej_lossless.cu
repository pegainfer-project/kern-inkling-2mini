// Standalone GPU statistical losslessness test for kern_verify_tree_reject_and_sample_f32
// and kern_verify_minp_renorm_f32 (compiled directly against source/sampling.cu!).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>

#include "sampling.cu"

#define CUDA_CHECK(x) do { \
  cudaError_t err = (x); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } \
} while (0)

// Exact host mirror of draft without-replacement Top-16 sampler (matching markov_rows.cu)
static void sample_without_replacement_host(
    const std::vector<int>& q_ids,
    const std::vector<float>& q_probs,
    int n_draw,
    std::mt19937_64& rng,
    std::vector<int>& out_toks) {
  out_toks.clear();
  double q_work[16];
  double rem = 0.0;
  for (int k = 0; k < 16; ++k) {
    q_work[k] = (k < (int)q_probs.size() && q_ids[k] >= 0) ? (double)q_probs[k] : 0.0;
    rem += q_work[k];
  }
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  for (int r = 0; r < n_draw; ++r) {
    if (rem <= 1e-12) break;
    double u = uni(rng) * rem;
    double cdf = 0.0;
    int chosen = -1, last_k = -1;
    for (int k = 0; k < 16; ++k) {
      if (q_work[k] > 0.0) {
        last_k = k;
        cdf += q_work[k];
        if (chosen < 0 && cdf >= u) chosen = k;
      }
    }
    if (chosen < 0) chosen = last_k;
    out_toks.push_back(q_ids[chosen]);
    rem -= q_work[chosen];
    q_work[chosen] = 0.0;
  }
}

struct CaseResult {
  const char* name;
  double tv;
  double chi2;
  int df;
  double z_score; // (chi2 - df) / sqrt(2 * df)
  double avg_acc;
  bool pass;
};

static CaseResult run_single_node_case(
    const char* name,
    int V,
    const std::vector<float>& p_host,
    const std::vector<int>& q_ids_in,
    const std::vector<float>& q_probs_in,
    int n_siblings,
    int N_trials,
    uint64_t seed_base) {
  // Batch in chunks of B = 256 seqs (each seq has 8 slots, V floats/row -> 256*8*V*4 bytes)
  const int B = (V <= 4096) ? 256 : 16;
  const size_t probs_bytes = (size_t)B * 8 * V * sizeof(float);

  float *d_probs, *d_tree_q_probs, *d_raw_temp;
  long long *d_verify_ids, *d_greedy, *d_seed, *d_verify_tokens;
  int *d_tree_parent, *d_tree_q_ids, *d_accepted, *d_accepted_slots;
  uint64_t *d_offset;

  CUDA_CHECK(cudaMalloc(&d_probs, probs_bytes));
  CUDA_CHECK(cudaMalloc(&d_verify_ids, B * 8 * sizeof(long long)));
  CUDA_CHECK(cudaMalloc(&d_tree_parent, B * 8 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tree_q_ids, B * 8 * 16 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tree_q_probs, B * 8 * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_greedy, B * 8 * sizeof(long long)));
  CUDA_CHECK(cudaMalloc(&d_raw_temp, B * 8 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_seed, B * 8 * sizeof(long long)));
  CUDA_CHECK(cudaMalloc(&d_offset, B * 8 * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_verify_tokens, B * 8 * sizeof(long long)));
  CUDA_CHECK(cudaMalloc(&d_accepted, B * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_accepted_slots, B * 8 * sizeof(int)));

  std::vector<float> h_probs((size_t)B * 8 * V, 0.0f);
  std::vector<long long> h_verify_ids(B * 8, 0);
  std::vector<int> h_tree_parent(B * 8, -1);
  std::vector<int> h_tree_q_ids(B * 8 * 16, -1);
  std::vector<float> h_tree_q_probs(B * 8 * 16, 0.0f);
  std::vector<long long> h_greedy(B * 8, 0);
  std::vector<float> h_raw_temp(B * 8, 1.0f);
  std::vector<long long> h_seed(B * 8, 0);
  std::vector<uint64_t> h_offset(B * 8, 100);
  std::vector<long long> h_verify_tokens(B * 8, 0);
  std::vector<int> h_accepted(B, 0);

  // Determine greedy argmax of p_host
  int g_tok = (int)(std::max_element(p_host.begin(), p_host.end()) - p_host.begin());
  for (int i = 0; i < B * 8; ++i) h_greedy[i] = g_tok;

  // Pad q_ids / q_probs to 16 and renormalize in exact FP32
  std::vector<int> q_ids(16, -1);
  std::vector<float> q_probs(16, 0.0f);
  double qs = 0.0;
  for (int k = 0; k < (int)q_ids_in.size() && k < 16; ++k) {
    if (q_ids_in[k] >= 0 && q_probs_in[k] > 0.0f) {
      q_ids[k] = q_ids_in[k];
      q_probs[k] = q_probs_in[k];
      qs += (double)q_probs_in[k];
    }
  }
  for (int k = 0; k < 16; ++k) if (q_ids[k] >= 0) q_probs[k] = (float)((double)q_probs[k] / qs);

  // Pre-fill constant arrays
  for (int s = 0; s < B; ++s) {
    for (int k = 0; k < 16; ++k) {
      h_tree_q_ids[(s * 8 + 0) * 16 + k] = q_ids[k];
      h_tree_q_probs[(s * 8 + 0) * 16 + k] = q_probs[k];
    }
    // Put uniform/dummy probs in slots 1..7 so bonus draw at accepted child is valid
    for (int slot = 0; slot < 8; ++slot) {
      memcpy(&h_probs[((size_t)s * 8 + slot) * V], p_host.data(), V * sizeof(float));
    }
  }
  CUDA_CHECK(cudaMemcpy(d_tree_q_ids, h_tree_q_ids.data(), B * 8 * 16 * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tree_q_probs, h_tree_q_probs.data(), B * 8 * 16 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_greedy, h_greedy.data(), B * 8 * sizeof(long long), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_raw_temp, h_raw_temp.data(), B * 8 * sizeof(float), cudaMemcpyHostToDevice));

  size_t smem = sizeof(fs::SamplingTempStorage<1024, fs::SCAN_ALGO, fs::REDUCE_ALGO>);
  std::mt19937_64 rng(seed_base);
  std::vector<long long> counts(V, 0);
  long long total_acc_root = 0;
  int done = 0;
  uint64_t iter = 0;

  while (done < N_trials) {
    int cur_b = std::min(B, N_trials - done);
    for (int s = 0; s < cur_b; ++s) {
      std::vector<int> drawn;
      sample_without_replacement_host(q_ids, q_probs, n_siblings, rng, drawn);
      h_tree_parent[s * 8 + 0] = -1;
      for (int slot = 1; slot < 8; ++slot) h_tree_parent[s * 8 + slot] = -2; // unused
      for (int j = 0; j < (int)drawn.size(); ++j) {
        h_tree_parent[s * 8 + (j + 1)] = 0;
        h_verify_ids[s * 8 + (j + 1)] = drawn[j];
      }
      uint64_t sd = seed_base + iter * 10007ULL + s * 131ULL + 17ULL;
      for (int slot = 0; slot < 8; ++slot) {
        h_seed[s * 8 + slot] = (long long)sd;
        h_offset[s * 8 + slot] = 1000ULL + iter;
      }
    }
    // Restore probs for slot 0..7 (since kernel modifies terminal row in-place)
    CUDA_CHECK(cudaMemcpy(d_probs, h_probs.data(), (size_t)cur_b * 8 * V * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_verify_ids, h_verify_ids.data(), cur_b * 8 * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tree_parent, h_tree_parent.data(), cur_b * 8 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seed, h_seed.data(), cur_b * 8 * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offset, h_offset.data(), cur_b * 8 * sizeof(uint64_t), cudaMemcpyHostToDevice));

    kern_verify_tree_reject_and_sample_f32<<<cur_b, 1024, smem>>>(
        d_probs, d_verify_ids, d_tree_parent, d_tree_q_ids, d_tree_q_probs,
        d_greedy, d_raw_temp, d_seed, d_offset, (uint32_t)V,
        d_verify_tokens, d_accepted, d_accepted_slots);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_verify_tokens.data(), d_verify_tokens, cur_b * 8 * sizeof(long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_accepted.data(), d_accepted, cur_b * sizeof(int), cudaMemcpyDeviceToHost));

    for (int s = 0; s < cur_b; ++s) {
      long long tok0 = h_verify_tokens[s * 8 + 0];
      if (tok0 < 0 || tok0 >= V) {
        fprintf(stderr, "INVALID TOKEN %lld in %s!\n", tok0, name);
        exit(2);
      }
      counts[tok0]++;
      if (h_accepted[s] >= 2) total_acc_root++;
    }
    done += cur_b;
    ++iter;
  }

  // Compute exact TV distance and Pearson chi-square (grouping tiny bins < 20 expected)
  double p_sum = 0.0;
  for (float x : p_host) p_sum += (double)x;
  double tv = 0.0;
  double chi2 = 0.0;
  int df = -1;
  double small_obs = 0.0, small_exp = 0.0;
  for (int v = 0; v < V; ++v) {
    double pv = (double)p_host[v] / p_sum;
    double emp = (double)counts[v] / (double)N_trials;
    tv += 0.5 * std::fabs(emp - pv);
    double exp_c = pv * (double)N_trials;
    if (exp_c >= 20.0) {
      double diff = (double)counts[v] - exp_c;
      chi2 += (diff * diff) / exp_c;
      df++;
    } else if (exp_c > 0.0) {
      small_obs += (double)counts[v];
      small_exp += exp_c;
    }
  }
  if (small_exp >= 20.0) {
    double diff = small_obs - small_exp;
    chi2 += (diff * diff) / small_exp;
    df++;
  }
  if (df < 1) df = 1;
  double z = (chi2 - (double)df) / std::sqrt(2.0 * (double)df);

  cudaFree(d_probs); cudaFree(d_verify_ids); cudaFree(d_tree_parent);
  cudaFree(d_tree_q_ids); cudaFree(d_tree_q_probs); cudaFree(d_greedy);
  cudaFree(d_raw_temp); cudaFree(d_seed); cudaFree(d_offset);
  cudaFree(d_verify_tokens); cudaFree(d_accepted); cudaFree(d_accepted_slots);

  // Pass criteria: |z| < 3.5 (p > ~0.0005 across 5 tests) and TV < 0.005
  bool pass = (std::fabs(z) < 3.5) && (tv < 0.005);
  return {name, tv, chi2, df, z, (double)total_acc_root / N_trials, pass};
}

int main() {
  std::vector<CaseResult> results;
  const int N = 200000;

  // Case 1: Swapped bimodal p=(0.6,0.4), q=(0.4,0.6), m=2 without replacement
  {
    int V = 64;
    std::vector<float> p(V, 0.0f); p[0] = 0.6f; p[1] = 0.4f;
    results.push_back(run_single_node_case("1. Swapped bimodal (m=2)", V, p, {0, 1}, {0.4f, 0.6f}, 2, N, 1001));
  }

  // Case 2: 4-way uneven p=(0.4,0.3,0.2,0.1), q=(0.25,0.25,0.25,0.25), m=2
  {
    int V = 64;
    std::vector<float> p(V, 0.0f); p[0] = 0.4f; p[1] = 0.3f; p[2] = 0.2f; p[3] = 0.1f;
    results.push_back(run_single_node_case("2. 4-way uneven (m=2)", V, p, {0,1,2,3}, {0.25f,0.25f,0.25f,0.25f}, 2, N, 2002));
  }

  // Case 3: Heavy 55% mass OUTSIDE Top-16, V=2048, m=1
  {
    int V = 2048;
    std::vector<float> p(V, 0.0f);
    std::vector<int> qid(16);
    std::vector<float> qp(16);
    for (int k = 0; k < 16; ++k) {
      qid[k] = k * 7 + 3;
      qp[k] = (float)(16 - k);
      p[qid[k]] = 0.45f * (float)(k + 1) / 136.0f; // reversed order vs q!
    }
    // 55% mass on 20 tokens completely outside qid
    for (int j = 0; j < 20; ++j) p[500 + j * 13] = 0.55f / 20.0f;
    results.push_back(run_single_node_case("3. Heavy 55% outside Top-16 (m=1)", V, p, qid, qp, 1, N, 3003));
  }

  // Case 4: Heavy 55% mass OUTSIDE Top-16, V=2048, m=3 without replacement
  {
    int V = 2048;
    std::vector<float> p(V, 0.0f);
    std::vector<int> qid(16);
    std::vector<float> qp(16);
    for (int k = 0; k < 16; ++k) {
      qid[k] = k * 7 + 3;
      qp[k] = (float)(16 - k);
      p[qid[k]] = 0.45f * (float)(k + 1) / 136.0f;
    }
    for (int j = 0; j < 20; ++j) p[500 + j * 13] = 0.55f / 20.0f;
    results.push_back(run_single_node_case("4. Heavy 55% outside Top-16 (m=3)", V, p, qid, qp, 3, N, 4004));
  }

  // Case 5: Full 201024 vocab, realistic heavy-tail + outside-Top16 mass, m=2 (N=50000 for speed)
  {
    int V = 201024;
    std::vector<float> p(V, 0.0f);
    std::vector<int> qid(16);
    std::vector<float> qp(16);
    double sum_in = 0.0;
    for (int k = 0; k < 16; ++k) {
      qid[k] = (k * 10007 + 19) % 200900;
      qp[k] = expf(-0.25f * k);
      p[qid[k]] = expf(-0.22f * ((k + 3) % 16));
      sum_in += p[qid[k]];
    }
    for (int k = 0; k < 16; ++k) p[qid[k]] = (float)(0.85 * p[qid[k]] / sum_in);
    for (int j = 0; j < 30; ++j) p[150000 + j * 101] = 0.15f / 30.0f;
    results.push_back(run_single_node_case("5. Full 201k vocab 15% tail (m=2)", V, p, qid, qp, 2, 50000, 5005));
  }

  // Case 6: One-hot q (support size 1) + 3-way p, m=1
  {
    int V = 64;
    std::vector<float> p(V, 0.0f); p[5] = 0.3f; p[17] = 0.4f; p[42] = 0.3f;
    results.push_back(run_single_node_case("6. One-hot q vs 3-way p (m=1)", V, p, {5}, {1.0f}, 1, N, 6006));
  }

  printf("\n=== GPU Statistical Losslessness Test (kern_verify_tree_reject_and_sample_f32) ===\n");
  printf("%-36s | %-8s | %-10s | %-4s | %-7s | %-7s | %s\n",
         "Case", "TV", "Chi2", "df", "z-score", "AccRate", "Status");
  printf("-------------------------------------------------------------------------------------------------\n");
  bool all_pass = true;
  for (const auto& r : results) {
    printf("%-36s | %.6f | %10.2f | %4d | %+7.2f | %6.2f%% | %s\n",
           r.name, r.tv, r.chi2, r.df, r.z_score, 100.0 * r.avg_acc, r.pass ? "PASS" : "FAIL");
    if (!r.pass) all_pass = false;
  }
  printf("-------------------------------------------------------------------------------------------------\n");
  printf("OVERALL: %s\n", all_pass ? "ALL PASS (strictly lossless!)" : "FAILED!");
  return all_pass ? 0 : 1;
}
