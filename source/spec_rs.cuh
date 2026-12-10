// SPDX-License-Identifier: Apache-2.0
// DSpark rejection-sampling verify: drafter samples x ~ q = softmax(y / T), target accepts with
// min(1, p(x) / q(x)) and redraws the first rejected row from norm(max(p - q, 0)).
// Included at the end of markov_rows.cu (reuses its FP8 fold helpers).
#pragma once

namespace rs {

constexpr float kNegInf = -__builtin_inff();
constexpr float kLn2 = 0.69314718f;
constexpr float kLog2e = 1.44269504f;
constexpr uint32_t kTag = 0x52530000u;  // ctr.w; curand's Philox (verify sampler) always has ctr.w == 0
constexpr int kLatPitch = 256 + 4;  // row stride 520 B: conflict-free 8 B fragment loads per half-warp
constexpr uint32_t kDomDraft = 1u, kDomAccept = 2u, kDomResid = 3u;

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float lg2(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}

__device__ __forceinline__ float uniform01(uint32_t bits) { return fmaf(static_cast<float>(bits), 0x1p-32f, 0x1p-33f); }

// Gumbel noise in log2 units: -log2(E), E = -ln(1 - w) ~ Exp(1). Series branch keeps E accurate for small w.
__device__ __forceinline__ float gumbel2(uint32_t bits) {
  const float w = uniform01(bits);
  const float e_small = w * fmaf(w, fmaf(w, fmaf(w, 0.25f, 0.33333334f), 0.5f), 1.0f);
  const float e = (w < 0.0625f) ? e_small : -kLn2 * lg2(1.0f - w);
  return -lg2(e);
}

struct Ctr {
  uint2 key;
  uint32_t c1, c2;
};

__device__ __forceinline__ Ctr ctr(long long seed, int pos, uint32_t dom, int step) {
  return {make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(static_cast<unsigned long long>(seed) >> 32)),
          static_cast<uint32_t>(pos), (dom << 8) | static_cast<uint32_t>(step)};
}

__device__ __forceinline__ uint4 draw(const Ctr& c, uint32_t i) { return philox(make_uint4(i, c.c1, c.c2, kTag), c.key); }

// Gumbel-max state with an online log2-sum-exp2 of the unperturbed scores, and (m1, s1) of the scores at T = 1.
struct SState {
  float key;
  int idx;
  float z2;
  float m;
  float s;
  float m1;
  float s1;
};

__device__ __forceinline__ SState init() { return {kNegInf, INT_MAX, kNegInf, kNegInf, 0.0f, kNegInf, 0.0f}; }

__device__ __forceinline__ void lse_push(float& m, float& s, float z2) {
  if (z2 > m) {
    s = fmaf(s, ex2(m - z2), 1.0f);
    m = z2;
  } else if (z2 != kNegInf) {
    s += ex2(z2 - m);
  }
}

__device__ __forceinline__ SState merge(SState a, const SState& b) {
  const bool take = b.key > a.key || (b.key == a.key && b.idx < a.idx);
  SState r = take ? b : a;
  const float nm = fmaxf(a.m, b.m);
  r.m = nm;
  r.s = (nm == kNegInf) ? 0.0f : a.s * ex2(a.m - nm) + b.s * ex2(b.m - nm);
  const float nm1 = fmaxf(a.m1, b.m1);
  r.m1 = nm1;
  r.s1 = (nm1 == kNegInf) ? 0.0f : a.s1 * ex2(a.m1 - nm1) + b.s1 * ex2(b.m1 - nm1);
  return r;
}

__device__ __forceinline__ SState shfl_down(const SState& a, int off) {
  return {__shfl_down_sync(0xffffffffu, a.key, off), __shfl_down_sync(0xffffffffu, a.idx, off),
          __shfl_down_sync(0xffffffffu, a.z2, off), __shfl_down_sync(0xffffffffu, a.m, off),
          __shfl_down_sync(0xffffffffu, a.s, off), __shfl_down_sync(0xffffffffu, a.m1, off),
          __shfl_down_sync(0xffffffffu, a.s1, off)};
}

template <int BLOCK>
__device__ __forceinline__ SState block_reduce(SState v) {
  __shared__ SState sh[BLOCK / 32];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = merge(v, shfl_down(v, off));
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = (threadIdx.x < BLOCK / 32) ? sh[threadIdx.x] : init();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = merge(v, shfl_down(v, off));
  }
  return v;
}

// Filtered target probability: probs holds the top-k / top-p renormalised row; min-p keeps entries
// >= pivot and renormalises by 1 / z (rownorm[row] = {pivot, 1 / z}).
__device__ __forceinline__ float target_p(float pr, float2 rn) { return pr >= rn.x ? pr * rn.y : 0.0f; }

// Drafter fold with Gumbel-max sampling at temperature T > 0 and argmax at T <= 0. Writes y (softcapped bf16
// logits) for the residual pass. K is permuted consistently for weight and latent so each lane's MMA A
// fragments for a row come from one 16 B load per 64-wide K chunk: physical k = kc*64 + tid4*16 + ks*4 + j
// holds logical slot j of the lane's {2t, 2t+1, 8+2t, 9+2t} in k16 block kc*4+ks. All loads of a tile issue
// before its MMAs. Q also sums the scores at T = 1 into ps1, relative to the max at T = 1.
template <bool Q>
__device__ __forceinline__ void sample_chunk8(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ w, const float* __restrict__ wscale,
    const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, float* __restrict__ ps1, int sb, int n_s, int step, float softcap, int vocab_padded, int vocab_unpadded,
    int num_steps, __nv_bfloat16 s_lat[8][kLatPitch], SState s_st[kMarkovWarps][8]) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;
  const int V = vocab_unpadded;
  const long long VP = vocab_padded;

  const uint64_t pol_first = make_policy_evict_first();
  const uint64_t pol_last = make_policy_evict_last();

  for (int i = tid; i < 8 * 64; i += blockDim.x) {
    const int r = i >> 6, c = (i & 63) * 4;
    *reinterpret_cast<uint2*>(&s_lat[r][c]) =
        r < n_s ? *reinterpret_cast<const uint2*>(latent + static_cast<long long>(sb + r) * 256 + c) : make_uint2(0u, 0u);
  }
  __syncthreads();

  const int total_tiles = (V + 15) >> 4;
  const int t_lo = (cta * total_tiles) / n_ctas;
  const int t_hi = ((cta + 1) * total_tiles) / n_ctas;
  const float inv_softcap = 1.0f / softcap;

  struct Lane {
    bool act;
    float zs, gs;
    Ctr c;
    const __nv_bfloat16* base;
    __nv_bfloat16* y;
  };
  auto lane_of = [&](int ls) {
    Lane L{};
    L.act = ls < n_s;
    if (!L.act) return L;
    const int s = sb + ls;
    const float t = temperature[s];
    const bool stoch = t > 0.0f;
    L.zs = stoch ? kLog2e / t : 1.0f;
    L.gs = stoch ? 1.0f : 0.0f;
    const long long row = static_cast<long long>(s) * num_steps + step;
    L.base = base + row * VP;
    L.y = ybuf + row * VP;
    L.c = ctr(seed[s], pos[s], kDomDraft, step);
    return L;
  };
  // MMA column (tid4) t holds seqs 2t, 2t+1, so with n_s <= 4 some columns are empty. The eval (RNG, softcap,
  // online lse) is the hot part, so a warp MMAs `nb` tiles, then each lane evaluates tile `jb` of the batch for
  // the seqs of column `col`, fetched from lane (gid, col).
  const int ap = n_s <= 2 ? 1 : n_s <= 4 ? 2 : 4;
  const int nb = 4 / ap;
  const int col = tid4 & (ap - 1);
  const int jb = tid4 / ap;
  const Lane L0 = lane_of(2 * col);
  const Lane L1 = lane_of(2 * col + 1);

  SState st0 = init();
  SState st1 = init();

  auto eval = [&](SState& st, const Lane& L, float dot, float fb, float bl, int v, float g) {
    const float sdot = __bfloat162float(__float2bfloat16_rn(dot));
    const float bias_bf = __bfloat162float(__float2bfloat16_rn(sdot + fb));
    const float x = __bfloat162float(__float2bfloat16_rn(bl + bias_bf));
    float y = __bfloat162float(__float2bfloat16_rn(softcap * tanh_approx_f32(x * inv_softcap)));
    if (isnan(y)) y = kNegInf;
    L.y[v] = __float2bfloat16_rn(y);
    const float z2 = y * L.zs;
    lse_push(st.m, st.s, z2);
    if constexpr (Q) lse_push(st.m1, st.s1, y * kLog2e);
    const float key = fmaf(g, L.gs, z2);
    if (key > st.key || (key == st.key && v < st.idx)) {
      st.key = key;
      st.idx = v;
      st.z2 = z2;
    }
  };
  auto ld_bf = [&](const __nv_bfloat16* p, bool ok) { return ok ? ld_bf16_evict_first(p, pol_first) : 0.0f; };

  auto tile_dot = [&](int tile, float (&d)[4]) {
    const int va = tile * 16 + gid;
    const int vb = va + 8;
    const bool ha = tile < t_hi && va < V, hb = tile < t_hi && vb < V;
    uint4 wr[2][4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      wr[0][kc] = ha ? ld_u4_policy(reinterpret_cast<const uint4*>(w + va * 256LL + kc * 64 + tid4 * 16), pol_last)
                     : make_uint4(0u, 0u, 0u, 0u);
      wr[1][kc] = hb ? ld_u4_policy(reinterpret_cast<const uint4*>(w + vb * 256LL + kc * 64 + tid4 * 16), pol_last)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const uint32_t ra[4] = {wr[0][kc].x, wr[0][kc].y, wr[0][kc].z, wr[0][kc].w};
      const uint32_t rb[4] = {wr[1][kc].x, wr[1][kc].y, wr[1][kc].z, wr[1][kc].w};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint2 lb = *reinterpret_cast<const uint2*>(&s_lat[gid][kc * 64 + tid4 * 16 + ks * 4]);
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(ra[ks])),
                          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(rb[ks])),
                          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(ra[ks] >> 16)),
                          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(rb[ks] >> 16)), lb.x, lb.y);
      }
    }
  };

  const int src = (lane & ~3) | col;
  for (int tile0 = t_lo + warp_id; tile0 < t_hi; tile0 += kMarkovWarps * nb) {
    const int tile = tile0 + jb * kMarkovWarps;
    const int va = tile * 16 + gid;
    const int vb = va + 8;
    const bool ha = tile < t_hi && va < V, hb = tile < t_hi && vb < V;
    const float sa = ha ? ld_f32_evict_last(wscale + va, pol_last) : 0.0f;
    const float sbs = hb ? ld_f32_evict_last(wscale + vb, pol_last) : 0.0f;
    const float fba = ld_bf(bias + va, ha), fbb = ld_bf(bias + vb, hb);
    const float b0a = ld_bf(L0.base + va, L0.act && ha), b0b = ld_bf(L0.base + vb, L0.act && hb);
    const float b1a = ld_bf(L1.base + va, L1.act && ha), b1b = ld_bf(L1.base + vb, L1.act && hb);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int j = 0; j < nb; ++j) {
      float dj[4];
      tile_dot(tile0 + j * kMarkovWarps, dj);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v = __shfl_sync(0xffffffffu, dj[i], src);
        if (j == jb) d[i] = v;
      }
    }

    if (ha) {
      if (L0.act) {
        const uint4 r = draw(L0.c, static_cast<uint32_t>(va));
        eval(st0, L0, d[0] * sa, fba, b0a, va, gumbel2(r.x));
        if (hb) eval(st0, L0, d[2] * sbs, fbb, b0b, vb, gumbel2(r.y));
      }
      if (L1.act) {
        const uint4 r = draw(L1.c, static_cast<uint32_t>(va));
        eval(st1, L1, d[1] * sa, fba, b1a, va, gumbel2(r.x));
        if (hb) eval(st1, L1, d[3] * sbs, fbb, b1b, vb, gumbel2(r.y));
      }
    }
  }

#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    st0 = merge(st0, shfl_down(st0, off));
    st1 = merge(st1, shfl_down(st1, off));
  }
  for (int off = 2; off >= ap; off >>= 1) {
    st0 = merge(st0, shfl_down(st0, off));
    st1 = merge(st1, shfl_down(st1, off));
  }
  if (gid == 0 && jb == 0) {
    if (2 * col < n_s) s_st[warp_id][2 * col] = st0;
    if (2 * col + 1 < n_s) s_st[warp_id][2 * col + 1] = st1;
  }
  __syncthreads();

  if (warp_id == 0) {
    for (int s = 0; s < n_s; ++s) {
      SState p = (lane < kMarkovWarps) ? s_st[lane][s] : init();
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) p = merge(p, shfl_down(p, off));
      if (lane == 0) {
        const long long o = static_cast<long long>(sb + s) * n_ctas + cta;
        pkey[o] = p.key;
        pidx[o] = p.idx;
        pz[o] = p.z2;
        pm[o] = p.m;
        ps[o] = p.s;
        if constexpr (Q) {
          const float t = temperature[sb + s];
          ps1[o] = p.m1 == kNegInf ? 0.0f : p.s1 * ex2(p.m1 - p.m * (t > 0.0f ? t : kLog2e));
        }
      }
    }
  }
}

}  // namespace rs

namespace rs {
template <bool Q>
__device__ __forceinline__ void sample_partial(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ fold_weight_fp8,
    const float* __restrict__ fold_scale, const __nv_bfloat16* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ base_logits, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, float* __restrict__ ps1, int seqs, int step, float softcap, int vocab_padded, int vocab_unpadded, int num_steps) {
  __shared__ __align__(16) __nv_bfloat16 s_lat[8][kLatPitch];
  __shared__ SState s_st[kMarkovWarps][8];
  for (int sb = 0; sb < seqs; sb += 8) {
    sample_chunk8<Q>(latent, fold_weight_fp8, fold_scale, fold_bias, base_logits, ybuf, temperature, seed, pos, pkey,
                      pidx, pz, pm, ps, ps1, sb, min(8, seqs - sb), step, softcap, vocab_padded, vocab_unpadded, num_steps,
                      s_lat, s_st);
    if (sb + 8 < seqs) __syncthreads();
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
}
}  // namespace rs

// grid [220] (same as the argmax fold), block 256. Partials per (seq, cta).
extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_fp8_rs_sample_partial(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ fold_weight_fp8,
    const float* __restrict__ fold_scale, const __nv_bfloat16* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ base_logits, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, int seqs, int step, float softcap, int vocab_padded, int vocab_unpadded, int num_steps) {
  rs::sample_partial<false>(latent, fold_weight_fp8, fold_scale, fold_bias, base_logits, ybuf, temperature, seed, pos, pkey,
                         pidx, pz, pm, ps, nullptr, seqs, step, softcap, vocab_padded, vocab_unpadded, num_steps);
}

// kern_markov_fold_fp8_rs_sample_partial, plus the T = 1 sum ps1 for kern_markov_rs_sample_final_qmax_pdl.
extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_fp8_rs_sample_qmax_partial(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ fold_weight_fp8,
    const float* __restrict__ fold_scale, const __nv_bfloat16* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ base_logits, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, float* __restrict__ ps1, int seqs, int step, float softcap, int vocab_padded, int vocab_unpadded, int num_steps) {
  rs::sample_partial<true>(latent, fold_weight_fp8, fold_scale, fold_bias, base_logits, ybuf, temperature, seed, pos, pkey,
                         pidx, pz, pm, ps, ps1, seqs, step, softcap, vocab_padded, vocab_unpadded, num_steps);
}

// SM103 seqs==1 fast path: 256-bit v8.u32 FP8 loads, contiguous 4-tile batch (coalesced bias/base/ybuf), 0 spills.
namespace rs {
struct u32x8_mk {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8_mk ld_u8_policy(const void* ptr, uint64_t pol) {
  u32x8_mk r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                 "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(ptr), "l"(pol));
  return r;
}

template <bool Q>
__device__ __forceinline__ void sample_partial_s1(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ w, const float* __restrict__ wscale,
    const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, float* __restrict__ ps1, int seqs, int step, float softcap, int vocab_padded, int vocab_unpadded, int num_steps) {
  if (seqs != 1) {
    sample_partial<Q>(latent, w, wscale, bias, base, ybuf, temperature, seed, pos, pkey, pidx, pz, pm, ps, ps1, seqs,
                      step, softcap, vocab_padded, vocab_unpadded, num_steps);
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int V = vocab_unpadded;

  const uint64_t pol_last = make_policy_evict_last();
  const uint64_t pol_first = make_policy_evict_first();

  const int total_b4 = (V + 63) >> 6;
  const int b_lo = (blockIdx.x * total_b4) / gridDim.x;
  const int b_hi = ((blockIdx.x + 1) * total_b4) / gridDim.x;

  __shared__ __align__(16) __nv_bfloat16 s_lat1[256];
  __shared__ rs::SState s_st1[kMarkovWarps];
  if (tid < 64) {
    reinterpret_cast<uint2*>(s_lat1)[tid] = reinterpret_cast<const uint2*>(latent)[tid];
  }
  __syncthreads();

  uint2 lb[16];
  if (gid == 0) {
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        lb[kc * 8 + ks] = *reinterpret_cast<const uint2*>(&s_lat1[kc * 128 + tid4 * 32 + ks * 4]);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) lb[i] = make_uint2(0u, 0u);
  }

  const float t = temperature[0];
  const bool stoch = t > 0.0f;
  const float zs = stoch ? (rs::kLog2e / t) : 1.0f;
  const float gs = stoch ? 1.0f : 0.0f;
  const float inv_softcap = 1.0f / softcap;
  const long long row_off = static_cast<long long>(step) * vocab_padded;
  const __nv_bfloat16* base_row = base + row_off;
  __nv_bfloat16* y_row = ybuf + row_off;
  const rs::Ctr c = rs::ctr(seed[0], pos[0], rs::kDomDraft, step);

  rs::SState st = rs::init();
  const int src = lane & ~3;

  auto tile_dot_regs = [&](const rs::u32x8_mk& ra0, const rs::u32x8_mk& rb0,
                           const rs::u32x8_mk& ra1, const rs::u32x8_mk& rb1,
                           float& out0, float& out2) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      mma_m16n8k16_bf16(d0, d1, d2, d3,
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(ra0.v[ks])),
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(rb0.v[ks])),
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(ra0.v[ks] >> 16)),
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(rb0.v[ks] >> 16)),
          lb[ks].x, lb[ks].y);
    }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      mma_m16n8k16_bf16(d0, d1, d2, d3,
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(ra1.v[ks])),
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(rb1.v[ks])),
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(ra1.v[ks] >> 16)),
          cvt_e4m3x2_to_bf16x2_mk(static_cast<uint16_t>(rb1.v[ks] >> 16)),
          lb[8 + ks].x, lb[8 + ks].y);
    }
    out0 = d0;
    out2 = d2;
  };

  auto tile_dot = [&](int tile, float& out0, float& out2) {
    const int va = tile * 16 + gid;
    const int vb = va + 8;
    const bool ha = va < V, hb = vb < V;
    const uint8_t* wa = w + static_cast<long long>(va) * 256 + tid4 * 32;
    const uint8_t* wb = w + static_cast<long long>(vb) * 256 + tid4 * 32;
    rs::u32x8_mk ra0 = ha ? rs::ld_u8_policy(wa, pol_last) : rs::u32x8_mk{};
    rs::u32x8_mk rb0 = hb ? rs::ld_u8_policy(wb, pol_last) : rs::u32x8_mk{};
    rs::u32x8_mk ra1 = ha ? rs::ld_u8_policy(wa + 128, pol_last) : rs::u32x8_mk{};
    rs::u32x8_mk rb1 = hb ? rs::ld_u8_policy(wb + 128, pol_last) : rs::u32x8_mk{};
    tile_dot_regs(ra0, rb0, ra1, rb1, out0, out2);
  };

  auto eval = [&](float dot, float fb, float bl, int v, float g) {
    const float sdot = __bfloat162float(__float2bfloat16_rn(dot));
    const float bias_bf = __bfloat162float(__float2bfloat16_rn(sdot + fb));
    const float x = __bfloat162float(__float2bfloat16_rn(bl + bias_bf));
    float y = __bfloat162float(__float2bfloat16_rn(softcap * tanh_approx_f32(x * inv_softcap)));
    if (isnan(y)) y = rs::kNegInf;
    y_row[v] = __float2bfloat16_rn(y);
    const float z2 = y * zs;
    rs::lse_push(st.m, st.s, z2);
    if constexpr (Q) rs::lse_push(st.m1, st.s1, y * rs::kLog2e);
    const float k = fmaf(g, gs, z2);
    if (k > st.key || (k == st.key && v < st.idx)) {
      st.key = k;
      st.idx = v;
      st.z2 = z2;
    }
  };

  for (int b4 = b_lo + warp; b4 < b_hi; b4 += kMarkovWarps) {
    const int tile0 = b4 * 4;
    const int tile = tile0 + tid4;
    const int va = tile * 16 + gid;
    const int vb = va + 8;
    const bool ha = va < V, hb = vb < V;

    const float sa = ha ? ld_f32_evict_last(wscale + va, pol_last) : 0.0f;
    const float sbs = hb ? ld_f32_evict_last(wscale + vb, pol_last) : 0.0f;
    const float fba = ha ? ld_bf16_evict_first(bias + va, pol_first) : 0.0f;
    const float fbb = hb ? ld_bf16_evict_first(bias + vb, pol_first) : 0.0f;
    const float b0a = ha ? ld_bf16_evict_first(base_row + va, pol_first) : 0.0f;
    const float b0b = hb ? ld_bf16_evict_first(base_row + vb, pol_first) : 0.0f;

    float my_d0 = 0.0f, my_d2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float dj0, dj2;
      tile_dot(tile0 + j, dj0, dj2);
      const float v0 = __shfl_sync(0xffffffffu, dj0, src);
      const float v2 = __shfl_sync(0xffffffffu, dj2, src);
      if (j == tid4) {
        my_d0 = v0;
        my_d2 = v2;
      }
    }

    if (ha) {
      const uint4 r = rs::draw(c, static_cast<uint32_t>(va));
      eval(my_d0 * sa, fba, b0a, va, rs::gumbel2(r.x));
      if (hb) eval(my_d2 * sbs, fbb, b0b, vb, rs::gumbel2(r.y));
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) st = rs::merge(st, rs::shfl_down(st, off));
  if (lane == 0) s_st1[warp] = st;
  __syncthreads();
  if (warp == 0) {
    rs::SState p = (lane < kMarkovWarps) ? s_st1[lane] : rs::init();
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) p = rs::merge(p, rs::shfl_down(p, off));
    if (lane == 0) {
      pkey[blockIdx.x] = p.key;
      pidx[blockIdx.x] = p.idx;
      pz[blockIdx.x] = p.z2;
      pm[blockIdx.x] = p.m;
      ps[blockIdx.x] = p.s;
      if constexpr (Q) {
        ps1[blockIdx.x] = p.m1 == rs::kNegInf ? 0.0f : p.s1 * rs::ex2(p.m1 - p.m * (t > 0.0f ? t : rs::kLog2e));
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

__device__ __forceinline__ void sample_final(
    const float* __restrict__ pkey, const int* __restrict__ pidx, const float* __restrict__ pz,
    const float* __restrict__ pm, const float* __restrict__ ps, const float* __restrict__ temperature,
    long long* __restrict__ out, int out_stride, float* __restrict__ logq, float* __restrict__ lse2,
    float* __restrict__ lqmax, const float* __restrict__ ps1, int step, int num_steps, int nb) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const float t = temperature[blockIdx.x];
  const float c = t > 0.0f ? t : kLog2e;
  SState v = init();
  for (int i = threadIdx.x; i < nb; i += 256) {
    const long long o = static_cast<long long>(blockIdx.x) * nb + i;
    v = merge(v, SState{pkey[o], pidx[o], pz[o], pm[o], ps[o], pm[o] * c, ps1 ? ps1[o] : 0.0f});
  }
  v = block_reduce<256>(v);
  if (threadIdx.x == 0) {
    const float l2 = v.m + __log2f(v.s);
    const long long r = static_cast<long long>(blockIdx.x) * num_steps + step;
    out[static_cast<long long>(blockIdx.x) * out_stride] = v.idx;
    logq[r] = temperature[blockIdx.x] > 0.0f ? (v.z2 - l2) * kLn2 : 0.0f;
    lse2[r] = l2;
    if (lqmax) lqmax[r] = -__log2f(v.s1) * kLn2;
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
}  // namespace rs

extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_fp8_rs_sample_partial_s1(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ w, const float* __restrict__ wscale,
    const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, int seqs, int step, float softcap, int vocab_padded, int vocab_unpadded, int num_steps) {
  rs::sample_partial_s1<false>(latent, w, wscale, bias, base, ybuf, temperature, seed, pos, pkey, pidx, pz, pm, ps,
                               nullptr, seqs, step, softcap, vocab_padded, vocab_unpadded, num_steps);
}

extern "C" __global__ __launch_bounds__(256, 2) void kern_markov_fold_fp8_rs_sample_qmax_partial_s1(
    const __nv_bfloat16* __restrict__ latent, const uint8_t* __restrict__ w, const float* __restrict__ wscale,
    const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ ybuf,
    const float* __restrict__ temperature, const long long* __restrict__ seed, const int* __restrict__ pos,
    float* __restrict__ pkey, int* __restrict__ pidx, float* __restrict__ pz, float* __restrict__ pm,
    float* __restrict__ ps, float* __restrict__ ps1, int seqs, int step, float softcap, int vocab_padded, int vocab_unpadded, int num_steps) {
  rs::sample_partial_s1<true>(latent, w, wscale, bias, base, ybuf, temperature, seed, pos, pkey, pidx, pz, pm, ps,
                              ps1, seqs, step, softcap, vocab_padded, vocab_unpadded, num_steps);
}

// grid [seqs], block 256. Draft id, log q(x) (natural log) and lse2 (log2-sum-exp2 of y / T * log2e).
extern "C" __global__ void kern_markov_rs_sample_final_pdl(
    const float* __restrict__ pkey, const int* __restrict__ pidx, const float* __restrict__ pz,
    const float* __restrict__ pm, const float* __restrict__ ps, const float* __restrict__ temperature,
    long long* __restrict__ out, int out_stride, float* __restrict__ logq, float* __restrict__ lse2, int step,
    int num_steps, int nb) {
  rs::sample_final(pkey, pidx, pz, pm, ps, temperature, out, out_stride, logq, lse2, nullptr, nullptr, step, num_steps, nb);
}

// kern_markov_rs_sample_final_pdl, plus log max_x q(x) (natural log) per step, q at T = 1 from ps1.
extern "C" __global__ void kern_markov_rs_sample_final_qmax_pdl(
    const float* __restrict__ pkey, const int* __restrict__ pidx, const float* __restrict__ pz,
    const float* __restrict__ pm, const float* __restrict__ ps, const float* __restrict__ temperature,
    long long* __restrict__ out, int out_stride, float* __restrict__ logq, float* __restrict__ lse2,
    float* __restrict__ lqmax, const float* __restrict__ ps1, int step, int num_steps, int nb) {
  rs::sample_final(pkey, pidx, pz, pm, ps, temperature, out, out_stride, logq, lse2, lqmax, ps1, step, num_steps, nb);
}

// grid [1], block 32. wide = every sequence's first `first` drafts have prod max q >= exp(log_threshold);
// narrow_lengths = lengths - shrink, the lengths a round `shrink` rows narrower sees.
extern "C" __global__ void kern_dspark_decide_pdl(
    const float* __restrict__ lqmax, const int* __restrict__ lengths, int* __restrict__ narrow_lengths,
    int* __restrict__ wide, int seqs, int num_steps, int first, float log_threshold, int shrink) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  int all = 1;
  for (int s = threadIdx.x; s < seqs; s += 32) {
    float l = 0.0f;
    for (int k = 0; k < first; ++k) l += lqmax[static_cast<long long>(s) * num_steps + k];
    all &= l >= log_threshold;
    narrow_lengths[s] = lengths[s] - shrink;
  }
  all = __all_sync(0xffffffffu, all);
  if (threadIdx.x == 0) *wide = all;
  __syncwarp();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// grid [rows], block 256. rownorm[row] = {pivot, 1 / z} for min-p on the renormalised probs row
// ({0, 1} when the row is greedy or min_p == 0).
extern "C" __global__ __launch_bounds__(256) void kern_rs_rownorm(
    const float* __restrict__ probs, const float* __restrict__ row_temperature, const float* __restrict__ row_min_p,
    float2* __restrict__ rownorm, int vocab_padded) {
  const int row = blockIdx.x;
  const float mp = row_min_p[row];
  if (row_temperature[row] <= 0.0f || mp <= 0.0f) {
    if (threadIdx.x == 0) rownorm[row] = make_float2(0.0f, 1.0f);
    return;
  }
  __shared__ float sh[8];
  const float4* p4 = reinterpret_cast<const float4*>(probs + static_cast<long long>(row) * vocab_padded);
  const int n4 = vocab_padded >> 2;
  auto reduce = [&](float v, auto op) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, off));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) r = op(r, sh[i]);
    __syncthreads();
    return r;
  };
  float mx = 0.0f;
  for (int i = threadIdx.x; i < n4; i += 256) {
    const float4 v = p4[i];
    mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }
  mx = reduce(mx, [](float a, float b) { return fmaxf(a, b); });
  const float pivot = mx * mp;
  float z = 0.0f;
  for (int i = threadIdx.x; i < n4; i += 256) {
    const float4 v = p4[i];
    z += (v.x >= pivot ? v.x : 0.0f) + (v.y >= pivot ? v.y : 0.0f) + (v.z >= pivot ? v.z : 0.0f) +
         (v.w >= pivot ? v.w : 0.0f);
  }
  z = reduce(z, [](float a, float b) { return a + b; });
  if (threadIdx.x == 0) rownorm[row] = make_float2(pivot, 1.0f / z);
}

// One thread per sequence. Accept chain u_i * q_i(x_i) < p_i(x_i); greedy sequences keep exact match.
// Accepted rows get tokens[row] = x_i so kern_spec_count sees the match; rej = first rejected row
// (num_steps when all are accepted, or for greedy sequences).
extern "C" __global__ void kern_rs_accept(
    const long long* __restrict__ draft, const float* __restrict__ logq, const float* __restrict__ probs,
    const float2* __restrict__ rownorm, long long* __restrict__ tokens, const float* __restrict__ temperature,
    const long long* __restrict__ seed, const int* __restrict__ pos, int* __restrict__ rej, int seqs, int num_steps,
    int block, int vocab_padded) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= seqs) return;
  if (temperature[s] <= 0.0f) {
    rej[s] = num_steps;
    return;
  }
  const long long* d = draft + static_cast<long long>(s) * num_steps;
  long long* tv = tokens + static_cast<long long>(s) * block;
  const rs::Ctr c = rs::ctr(seed[s], pos[s], rs::kDomAccept, 0);
  int i = 0;
  for (; i < num_steps; ++i) {
    const long long x = d[i];
    const long long row = static_cast<long long>(s) * block + i;
    const float p = rs::target_p(probs[row * vocab_padded + x], rownorm[row]);
    const float u = rs::uniform01(rs::draw(c, static_cast<uint32_t>(i)).x);
    if (!(u * __expf(logq[static_cast<long long>(s) * num_steps + i]) < p)) break;
    tv[i] = x;
  }
  rej[s] = i;
}

// grid [seqs, nb], block 256: Gumbel-max over log(max(p - q, 0)) at the first rejected row.
extern "C" __global__ __launch_bounds__(256) void kern_rs_resid_partial(
    const __nv_bfloat16* __restrict__ ybuf, const float* __restrict__ probs, const float2* __restrict__ rownorm,
    const float* __restrict__ lse2, const float* __restrict__ temperature, const long long* __restrict__ seed,
    const int* __restrict__ pos, const int* __restrict__ rej, float* __restrict__ pkey, int* __restrict__ pidx,
    int vocab_padded, int vocab_unpadded, int num_steps, int block) {
  asm volatile("griddepcontrol.wait;\n" ::);
  const int s = blockIdx.x;
  const int nb = gridDim.y;
  const int j = rej[s];
  const float t = temperature[s];
  rs::SState best = rs::init();
  if (t > 0.0f && j < num_steps) {
    const long long qrow = static_cast<long long>(s) * num_steps + j;
    const long long prow = static_cast<long long>(s) * block + j;
    const __nv_bfloat16* y = ybuf + qrow * vocab_padded;
    const float* p = probs + prow * vocab_padded;
    const float2 rn = rownorm[prow];
    const float zs = rs::kLog2e / t;
    const float l2 = lse2[qrow];
    const rs::Ctr c = rs::ctr(seed[s], pos[s], rs::kDomResid, j);
    const int n4 = (vocab_unpadded + 3) >> 2;
    const int chunk = (n4 + nb - 1) / nb;
    const int lo = blockIdx.y * chunk, hi = min(lo + chunk, n4);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      const float4 pv = __ldcs(reinterpret_cast<const float4*>(p) + i);
      const uint2 yr = __ldcs(reinterpret_cast<const uint2*>(y) + i);
      const uint4 r = rs::draw(c, static_cast<uint32_t>(i));
      const float pa[4] = {pv.x, pv.y, pv.z, pv.w};
      const uint32_t ra[4] = {r.x, r.y, r.z, r.w};
      const uint32_t yw[2] = {yr.x, yr.y};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int v = 4 * i + e;
        const unsigned short h = static_cast<unsigned short>(yw[e >> 1] >> (16 * (e & 1)));
        const float yv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
        const float rr = rs::target_p(pa[e], rn) - rs::ex2(yv * zs - l2);
        const float key = (v < vocab_unpadded && rr > 0.0f) ? rs::lg2(rr) + rs::gumbel2(ra[e]) : rs::kNegInf;
        if (key > best.key) {
          best.key = key;
          best.idx = v;
        }
      }
    }
  }
  best = rs::block_reduce<256>(best);
  if (threadIdx.x == 0) {
    pkey[static_cast<long long>(s) * nb + blockIdx.y] = best.key;
    pidx[static_cast<long long>(s) * nb + blockIdx.y] = best.idx;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
}

// grid [seqs], block 256. tokens[seq * block + j] = residual draw at the first rejected row j.
extern "C" __global__ void kern_rs_resid_final_pdl(
    const float* __restrict__ pkey, const int* __restrict__ pidx, const float* __restrict__ temperature,
    const int* __restrict__ rej, long long* __restrict__ tokens, int block, int num_steps, int nb) {
  asm volatile("griddepcontrol.wait;\n" ::);
  const long long o = static_cast<long long>(blockIdx.x) * nb + threadIdx.x;
  rs::SState v = (threadIdx.x < nb) ? rs::SState{pkey[o], pidx[o], 0.0f, rs::kNegInf, 0.0f, rs::kNegInf, 0.0f} : rs::init();
  v = rs::block_reduce<256>(v);
  const int j = rej[blockIdx.x];
  if (threadIdx.x == 0 && temperature[blockIdx.x] > 0.0f && j < num_steps && v.key != rs::kNegInf)
    tokens[static_cast<long long>(blockIdx.x) * block + j] = v.idx;
}
