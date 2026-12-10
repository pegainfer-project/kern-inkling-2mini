// Teacher top-k for draft distillation: per row of processed logits (softcap + padded-vocab mask
// already applied, masked entries -inf), the k largest entries over the full vocab with their
// log-softmax values and the probability mass they cover.
//
//   ids  [rows, K] i32  sorted by logit descending, ties by smaller id
//   logp [rows, K] f32  logit - logsumexp(row)
//   mass [rows]    f32  sum_k exp(logp)
//
// Exact radix select on order-preserving u32 keys (8-bit digits, early exit once the threshold
// digit's bucket is taken whole), then a bitonic sort of the survivors. Deterministic: fixed
// per-thread traversal, fixed reduction trees, ties resolved by id.
// Grid: [rows, 1, 1], Block: [kThreads, 1, 1].
#include <cstdint>

namespace {

constexpr int kThreads = 1024;
constexpr int kWarps = kThreads / 32;
constexpr int kCap = 256;

__device__ __forceinline__ uint32_t key_of(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float float_of(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ bool before(uint32_t ka, int ia, uint32_t kb, int ib) {
  return ka > kb || (ka == kb && ia < ib);
}

struct Smem {
  int hist[256];
  uint32_t keys[kCap];
  int idx[kCap];
  float red_m[kWarps];
  float red_s[kWarps];
  uint32_t prefix;
  uint32_t mask;
  int need;
  int done;
  int count;
  float lse;
};

__device__ __forceinline__ void merge(float& m, float& s, float m2, float s2) {
  const float mm = fmaxf(m, m2);
  if (mm == -__builtin_inff()) return;
  s = s * __expf(m - mm) + s2 * __expf(m2 - mm);
  m = mm;
}

// Picks the digit bucket holding the need-th largest key; returns true when that bucket is taken
// whole (the survivors are then exactly the keys >= prefix).
__device__ bool pick(Smem& sm, int shift) {
  if (threadIdx.x == 0) {
    int cum = 0, b = 255;
    for (; b > 0 && cum + sm.hist[b] < sm.need; --b) cum += sm.hist[b];
    sm.need -= cum;
    sm.prefix |= uint32_t(b) << shift;
    sm.mask |= 0xffu << shift;
    sm.done = sm.hist[b] == sm.need;
  }
  __syncthreads();
  return sm.done;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads) kern_teacher_topk_f32(
    const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ logp,
    float* __restrict__ mass, int rows, int vocab, int k) {
  __shared__ Smem sm;
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<long long>(row) * vocab);
  const int n4 = vocab / 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  for (int i = tid; i < 256; i += kThreads) sm.hist[i] = 0;
  if (tid == 0) {
    sm.prefix = 0;
    sm.mask = 0;
    sm.need = k;
    sm.count = 0;
  }
  __syncthreads();

  float m = -__builtin_inff(), s = 0.f;
  for (int i = tid; i < n4; i += kThreads) {
    const float4 v = row4[i];
    const float e[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      merge(m, s, e[j], 1.f);
      atomicAdd(&sm.hist[key_of(e[j]) >> 24], 1);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
  if (lane == 0) {
    sm.red_m[warp] = m;
    sm.red_s[warp] = s;
  }
  __syncthreads();
  if (tid == 0) {
    float bm = -__builtin_inff(), bs = 0.f;
    for (int w = 0; w < kWarps; ++w) merge(bm, bs, sm.red_m[w], sm.red_s[w]);
    sm.lse = bm + __logf(bs);
  }

  bool done = pick(sm, 24);
  for (int shift = 16; !done && shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += kThreads) sm.hist[i] = 0;
    __syncthreads();
    const uint32_t prefix = sm.prefix, mask = sm.mask;
    for (int i = tid; i < n4; i += kThreads) {
      const float4 v = row4[i];
      const float e[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t key = key_of(e[j]);
        if ((key & mask) == prefix) atomicAdd(&sm.hist[(key >> shift) & 0xffu], 1);
      }
    }
    __syncthreads();
    done = pick(sm, shift);
  }

  const uint32_t threshold = sm.prefix;
  for (int i = tid; i < n4; i += kThreads) {
    const float4 v = row4[i];
    const float e[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t key = key_of(e[j]);
      if (done ? key >= threshold : key > threshold) {
        const int at = atomicAdd(&sm.count, 1);
        sm.keys[at] = key;
        sm.idx[at] = 4 * i + j;
      }
    }
  }
  __syncthreads();
  // Ties at an exact threshold: the smallest ids, taken in index order.
  for (int base = 0, need = done ? 0 : sm.need; need > 0 && base < n4; base += kThreads) {
    const int i = base + tid;
    int c = 0;
    uint32_t keys4[4] = {0u, 0u, 0u, 0u};
    if (i < n4) {
      const float4 v = row4[i];
      keys4[0] = key_of(v.x);
      keys4[1] = key_of(v.y);
      keys4[2] = key_of(v.z);
      keys4[3] = key_of(v.w);
#pragma unroll
      for (int j = 0; j < 4; ++j) c += keys4[j] == threshold;
    }
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += t;
    }
    if (lane == 31) sm.hist[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int w = lane < kWarps ? sm.hist[lane] : 0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, w, o);
        if (lane >= o) w += t;
      }
      if (lane < kWarps) sm.hist[32 + lane] = w;
    }
    __syncthreads();
    int rank = incl - c + (warp ? sm.hist[32 + warp - 1] : 0);
    const int total = sm.hist[32 + kWarps - 1];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (keys4[j] == threshold && rank < need) {
        sm.keys[k - need + rank] = threshold;
        sm.idx[k - need + rank] = 4 * i + j;
        ++rank;
      } else if (keys4[j] == threshold) {
        ++rank;
      }
    need -= total;
    __syncthreads();
  }
  if (tid == 0 && !done) sm.count = k;
  __syncthreads();

  const int count = sm.count;
  int n = 1;
  while (n < count) n <<= 1;
  for (int i = count + tid; i < n; i += kThreads) {
    sm.keys[i] = 0u;
    sm.idx[i] = 0x7fffffff;
  }
  __syncthreads();
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < n; i += kThreads) {
        const int j = i ^ stride;
        if (j > i) {
          const bool desc = (i & size) == 0;
          const bool swap = desc ? before(sm.keys[j], sm.idx[j], sm.keys[i], sm.idx[i])
                                 : before(sm.keys[i], sm.idx[i], sm.keys[j], sm.idx[j]);
          if (swap) {
            const uint32_t tk = sm.keys[i];
            sm.keys[i] = sm.keys[j];
            sm.keys[j] = tk;
            const int ti = sm.idx[i];
            sm.idx[i] = sm.idx[j];
            sm.idx[j] = ti;
          }
        }
      }
      __syncthreads();
    }
  }

  const float lse = sm.lse;
  const long long out = static_cast<long long>(row) * k;
  if (warp == 0) {
    float acc = 0.f;
    for (int i = lane; i < k; i += 32) {
      const float lp = float_of(sm.keys[i]) - lse;
      ids[out + i] = sm.idx[i];
      logp[out + i] = lp;
      acc += __expf(lp);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) mass[row] = acc;
  }
}
