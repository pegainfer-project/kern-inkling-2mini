// SPDX-License-Identifier: Apache-2.0
// Body of kern_attn_full_verify_split{,_q10} in rel_verify_sm120.cu, included once per verify row count.
// Expects `using R = VerifyRows<QLEN>;` and the kernel parameters in scope. Kept out of a
// device function so each entry is optimised with its own __launch_bounds__ (identical QLEN=8 code).
  const int gsplit = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tig = lane & 3;

  __shared__ VerifySmem<R::kM> smem;
  zero_pad_rel<R::kQlen>(smem.rel, tid);

  const int seqs = seqs_of<R::kQlen>(num_tokens);
  int req = 0;
  int split = gsplit;
  int num_splits = total_splits;
  int n_pages = 0;

  if (seqs <= 1) {
    const int sl = SeqLens[0];
    n_pages = (sl > 0) ? ((sl + kPage - 1) >> 6) : 0;
  } else if (seqs > 8) {
    SplitPlan* sh_plan = reinterpret_cast<SplitPlan*>(&smem.m[0][0]);
    if (tid == 0) {
      *sh_plan = locate_split(SeqLens, seqs, total_splits, gsplit);
    }
    __syncthreads();
    const SplitPlan plan = *sh_plan;
    __syncthreads();
    if (plan.req < 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      return;
    }
    req = plan.req;
    split = plan.split;
    num_splits = plan.num_splits;
    n_pages = plan.n_pages;
  } else {
    int* sh_sp = reinterpret_cast<int*>(&smem.m[0][0]);
    int* sh_np = reinterpret_cast<int*>(&smem.m[0][8]);
    if (tid == 0) {
      compute_dyn_splits_smem(SeqLens, seqs, total_splits, sh_sp, sh_np);
    }
    __syncthreads();
    int rem = gsplit;
    req = -1;
    for (int r = 0; r < seqs; ++r) {
      const int sp_r = sh_sp[r];
      if (rem < sp_r) {
        req = r;
        split = rem;
        num_splits = sp_r;
        n_pages = sh_np[r];
        break;
      }
      rem -= sp_r;
    }
    if (req < 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      return;
    }
  }

  const int q_start = req * R::kQlen;
  const int seqlen_k = SeqLens[req];

  const int base_pages = (num_splits > 0) ? (n_pages / num_splits) : 0;
  const int rem_pages = (num_splits > 0) ? (n_pages % num_splits) : 0;
  const int page_start = split * base_pages + (split < rem_pages ? split : rem_pages);
  const int page_count = base_pages + (split < rem_pages ? 1 : 0);
  const int page_end = page_start + page_count;

  if (page_count <= 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (tid < R::kRows) {
      const int tok = tid / kGroup;
      const int head = kv_head * kGroup + (tid - tok * kGroup);
      const int64_t part = (static_cast<int64_t>(split) * num_tokens + (q_start + tok)) * kHeads + head;
      LsePart[part] = kNegInf;
    }
    return;
  }

  const int past = seqlen_k - R::kQlen;
  const int n_bulk_pages = (past >= kRelExtent - 1) ? ((past - (kRelExtent - 1)) >> 6) : 0;
  const int bulk_end = (page_end < n_bulk_pages) ? page_end : n_bulk_pages;
  const int bulk_count = (bulk_end > page_start) ? (bulk_end - page_start) : 0;
  const int tail_start = (page_start > n_bulk_pages) ? page_start : n_bulk_pages;
  const int tail_count = (page_end > tail_start) ? (page_end - tail_start) : 0;

  const int32_t* bt = BlockTable + static_cast<int64_t>(req) * table_width;
  int cur_page = bt[page_start];

  // For bulk splits (page_start < n_bulk_pages, strictly >= 16 pages older than newest page written by prologue!),
  // prefetch BOTH K_0 and V_0 BEFORE griddepcontrol.wait to overlap DRAM latency with attn_prologue_full_verify!
  if (bulk_count > 0) {
    cp_async_page_tile<false, false>(smem.k[0], KVState, kv_head, cur_page, page_start << 6, seqlen_k, tid, true);
    cp_async_page_tile<true, true>(smem.v, KVState, kv_head, cur_page, page_start << 6, seqlen_k, tid, true);
    cp_async_commit();
  }

  // Wait for attn_prologue_full_verify to finish writing Q, Rel, and newest KV page.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  if (bulk_count == 0) {
    cp_async_page_tile<false, false>(smem.k[0], KVState, kv_head, cur_page, tail_start << 6, seqlen_k, tid, false);
    cp_async_rel_tile<R::kQlen>(smem.rel, Rel, q_start, kv_head, past, tail_start << 6, tid, false);
    cp_async_commit();
  }

  __shared__ alignas(16) bf16 smem_q[R::kQSmem ? R::kM : 1][kQPitch];
  QOperand<R::kQlen, R::kQSmem> qop;
  qop.load(Q, q_start, kv_head, gid, tig, smem_q, tid);

  const float qk_scale = sm_scale * kLog2E;

  float m_i[R::kTiles][2];
  float l_i[R::kTiles][2];
  float acc[2][R::kTiles][4];
#pragma unroll
  for (int mt = 0; mt < R::kTiles; ++mt) {
    m_i[mt][0] = kNegInf; m_i[mt][1] = kNegInf;
    l_i[mt][0] = 0.0f;    l_i[mt][1] = 0.0f;
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      acc[dt][mt][0] = 0.0f; acc[dt][mt][1] = 0.0f;
      acc[dt][mt][2] = 0.0f; acc[dt][mt][3] = 0.0f;
    }
  }

  const int k_local0 = w * 16 + gid;
  const int k_local1 = k_local0 + 8;

  // ---------------- Phase A: Ultra-Tight Pure-Bulk Loop (dist >= 1024, ZERO Rel, ZERO Mask) ----------------
  for (int it = 0; it < bulk_count; ++it) {
    const int cur = it & 1;
    const int nxt = cur ^ 1;
    const int p_idx = page_start + it;
    const int page = cur_page;

    if (it == 0) {
      // K_0 + V_0 were prefetched together before griddepcontrol.wait!
      cp_async_wait<0>();
    } else {
      cp_async_page_tile<true, true>(smem.v, KVState, kv_head, page, p_idx << 6, seqlen_k, tid, true);
      cp_async_commit();
      cp_async_wait<1>();
    }
    __syncthreads();

    float s[R::kTiles][4];
    compute_kq_tile_ldm(s, smem.k[cur], qop, w, lane);

    const bool page_ok = (page >= 0);
#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const float wm0 = page_ok ? (col_reduce_max8(fmaxf(s[mt][0], s[mt][2])) * qk_scale) : kNegInf;
      const float wm1 = page_ok ? (col_reduce_max8(fmaxf(s[mt][1], s[mt][3])) * qk_scale) : kNegInf;
      if (gid == 0) {
        smem.m[w][m0] = wm0;
        smem.m[w][m1] = wm1;
      }
    }
    __syncthreads();

    float alpha[R::kTiles][2];
#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const float tm0 = fmaxf(fmaxf(smem.m[0][m0], smem.m[1][m0]), fmaxf(smem.m[2][m0], smem.m[3][m0]));
      const float tm1 = fmaxf(fmaxf(smem.m[0][m1], smem.m[1][m1]), fmaxf(smem.m[2][m1], smem.m[3][m1]));
      const float mn0 = fmaxf(m_i[mt][0], tm0);
      const float mn1 = fmaxf(m_i[mt][1], tm1);
      const float ms0 = (mn0 == kNegInf) ? 0.0f : mn0;
      const float ms1 = (mn1 == kNegInf) ? 0.0f : mn1;
      alpha[mt][0] = ex2_approx(m_i[mt][0] - ms0);
      alpha[mt][1] = ex2_approx(m_i[mt][1] - ms1);
      m_i[mt][0] = mn0;
      m_i[mt][1] = mn1;

      const float p00 = page_ok ? ex2_approx(__fmaf_rn(s[mt][0], qk_scale, -ms0)) : 0.0f;
      const float p01 = page_ok ? ex2_approx(__fmaf_rn(s[mt][1], qk_scale, -ms1)) : 0.0f;
      const float p10 = page_ok ? ex2_approx(__fmaf_rn(s[mt][2], qk_scale, -ms0)) : 0.0f;
      const float p11 = page_ok ? ex2_approx(__fmaf_rn(s[mt][3], qk_scale, -ms1)) : 0.0f;

      smem.p[m0][k_local0] = __float2bfloat16_rn(p00);
      smem.p[m1][k_local0] = __float2bfloat16_rn(p01);
      smem.p[m0][k_local1] = __float2bfloat16_rn(p10);
      smem.p[m1][k_local1] = __float2bfloat16_rn(p11);

      const float wl0 = col_reduce_sum8(p00 + p10);
      const float wl1 = col_reduce_sum8(p01 + p11);
      if (gid == 0) {
        smem.l[w][m0] = wl0;
        smem.l[w][m1] = wl1;
      }
    }

    if (it + 1 < bulk_count) {
      cur_page = bt[p_idx + 1];
      cp_async_page_tile<false, false>(smem.k[nxt], KVState, kv_head, cur_page, (p_idx + 1) << 6, seqlen_k, tid, true);
      cp_async_commit();
      if (it > 0) cp_async_wait<1>();
    } else if (tail_count > 0) {
      cur_page = bt[tail_start];
      cp_async_page_tile<false, false>(smem.k[0], KVState, kv_head, cur_page, tail_start << 6, seqlen_k, tid, false);
      cp_async_rel_tile<R::kQlen>(smem.rel, Rel, q_start, kv_head, past, tail_start << 6, tid, false);
      cp_async_commit();
      if (it > 0) cp_async_wait<1>();
    } else if (it > 0) {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const float sum0 = (smem.l[0][m0] + smem.l[1][m0]) + (smem.l[2][m0] + smem.l[3][m0]);
      const float sum1 = (smem.l[0][m1] + smem.l[1][m1]) + (smem.l[2][m1] + smem.l[3][m1]);
      l_i[mt][0] = __fmaf_rn(l_i[mt][0], alpha[mt][0], sum0);
      l_i[mt][1] = __fmaf_rn(l_i[mt][1], alpha[mt][1], sum1);
#pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        acc[dt][mt][0] *= alpha[mt][0];
        acc[dt][mt][1] *= alpha[mt][1];
        acc[dt][mt][2] *= alpha[mt][0];
        acc[dt][mt][3] *= alpha[mt][1];
      }
    }

    compute_vp_tile_ldm<4>(acc, smem.v, smem.p, w, lane, gid, tig);

    if (it + 1 < bulk_count || tail_count > 0) {
      __syncthreads();
    }
  }

  // ---------------- Phase B: Causal + Rel-Bias Tail Loop (<= 17 pages at long context) ----------------
  const int rev0 = (kBN - 1) - k_local0;
  const int rev1 = (kBN - 1) - k_local1;
  for (int it = 0; it < tail_count; ++it) {
    const int cur = it & 1;
    const int nxt = cur ^ 1;
    const int p_idx = tail_start + it;
    const int k0 = p_idx << 6;
    const int page = cur_page;

    cp_async_page_tile<true, true>(smem.v, KVState, kv_head, page, k0, seqlen_k, tid, false);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    float s[R::kTiles][4];
    compute_kq_tile_ldm(s, smem.k[cur], qop, w, lane);

    const bool page_ok = (page >= 0);
    const int k_abs0 = k0 + k_local0;
    const int k_abs1 = k0 + k_local1;
    const bool kv_ok0 = page_ok && (k_abs0 < seqlen_k);
    const bool kv_ok1 = page_ok && (k_abs1 < seqlen_k);

#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const int tok0 = m0 / kGroup;
      const int tok1 = m1 / kGroup;
      const int sh0 = ((past + tok0) - (k0 + kBN - 1)) & 7;
      const int sh1 = ((past + tok1) - (k0 + kBN - 1)) & 7;

      const int dist00 = (past + tok0) - k_abs0;
      const int dist01 = (past + tok1) - k_abs0;
      const int dist10 = (past + tok0) - k_abs1;
      const int dist11 = (past + tok1) - k_abs1;
      const bool v00 = kv_ok0 && (dist00 >= 0);
      const bool v01 = kv_ok0 && (dist01 >= 0);
      const bool v10 = kv_ok1 && (dist10 >= 0);
      const bool v11 = kv_ok1 && (dist11 >= 0);

      s[mt][0] = v00 ? __fmaf_rn(s[mt][0], qk_scale, __bfloat162float(smem.rel[m0][rev0 + sh0]) * kLog2E) : kNegInf;
      s[mt][1] = v01 ? __fmaf_rn(s[mt][1], qk_scale, __bfloat162float(smem.rel[m1][rev0 + sh1]) * kLog2E) : kNegInf;
      s[mt][2] = v10 ? __fmaf_rn(s[mt][2], qk_scale, __bfloat162float(smem.rel[m0][rev1 + sh0]) * kLog2E) : kNegInf;
      s[mt][3] = v11 ? __fmaf_rn(s[mt][3], qk_scale, __bfloat162float(smem.rel[m1][rev1 + sh1]) * kLog2E) : kNegInf;

      const float wm0 = col_reduce_max8(fmaxf(s[mt][0], s[mt][2]));
      const float wm1 = col_reduce_max8(fmaxf(s[mt][1], s[mt][3]));
      if (gid == 0) {
        smem.m[w][m0] = wm0;
        smem.m[w][m1] = wm1;
      }
    }
    __syncthreads();

    float alpha[R::kTiles][2];
#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const float tm0 = fmaxf(fmaxf(smem.m[0][m0], smem.m[1][m0]), fmaxf(smem.m[2][m0], smem.m[3][m0]));
      const float tm1 = fmaxf(fmaxf(smem.m[0][m1], smem.m[1][m1]), fmaxf(smem.m[2][m1], smem.m[3][m1]));
      const float mn0 = fmaxf(m_i[mt][0], tm0);
      const float mn1 = fmaxf(m_i[mt][1], tm1);
      const float ms0 = (mn0 == kNegInf) ? 0.0f : mn0;
      const float ms1 = (mn1 == kNegInf) ? 0.0f : mn1;
      alpha[mt][0] = ex2_approx(m_i[mt][0] - ms0);
      alpha[mt][1] = ex2_approx(m_i[mt][1] - ms1);
      m_i[mt][0] = mn0;
      m_i[mt][1] = mn1;

      const float p00 = ex2_approx(s[mt][0] - ms0);
      const float p01 = ex2_approx(s[mt][1] - ms1);
      const float p10 = ex2_approx(s[mt][2] - ms0);
      const float p11 = ex2_approx(s[mt][3] - ms1);

      smem.p[m0][k_local0] = __float2bfloat16_rn(p00);
      smem.p[m1][k_local0] = __float2bfloat16_rn(p01);
      smem.p[m0][k_local1] = __float2bfloat16_rn(p10);
      smem.p[m1][k_local1] = __float2bfloat16_rn(p11);

      const float wl0 = col_reduce_sum8(p00 + p10);
      const float wl1 = col_reduce_sum8(p01 + p11);
      if (gid == 0) {
        smem.l[w][m0] = wl0;
        smem.l[w][m1] = wl1;
      }
    }

    if (it + 1 < tail_count) {
      cur_page = bt[p_idx + 1];
      cp_async_page_tile<false, false>(smem.k[nxt], KVState, kv_head, cur_page, (p_idx + 1) << 6, seqlen_k, tid, false);
      cp_async_rel_tile<R::kQlen>(smem.rel, Rel, q_start, kv_head, past, (p_idx + 1) << 6, tid, false);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const float sum0 = (smem.l[0][m0] + smem.l[1][m0]) + (smem.l[2][m0] + smem.l[3][m0]);
      const float sum1 = (smem.l[0][m1] + smem.l[1][m1]) + (smem.l[2][m1] + smem.l[3][m1]);
      l_i[mt][0] = __fmaf_rn(l_i[mt][0], alpha[mt][0], sum0);
      l_i[mt][1] = __fmaf_rn(l_i[mt][1], alpha[mt][1], sum1);
#pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        acc[dt][mt][0] *= alpha[mt][0];
        acc[dt][mt][1] *= alpha[mt][1];
        acc[dt][mt][2] *= alpha[mt][0];
        acc[dt][mt][3] *= alpha[mt][1];
      }
    }

    compute_vp_tile_ldm<4>(acc, smem.v, smem.p, w, lane, gid, tig);

    if (it + 1 < tail_count) {
      __syncthreads();
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  __syncthreads();
  static_assert(sizeof(float) * R::kM * kHeadDim <= sizeof(smem.k) + sizeof(smem.v), "O staging spans k[2] + v");
  float (*smem_o)[kHeadDim] = reinterpret_cast<float (*)[kHeadDim]>(&smem.k[0][0]);

#pragma unroll
  for (int mt = 0; mt < R::kTiles; ++mt) {
    const int m0 = mt * 8 + tig * 2;
    const int m1 = m0 + 1;
    const float inv0 = (l_i[mt][0] == 0.0f) ? 0.0f : (v_scale / l_i[mt][0]);
    const float inv1 = (l_i[mt][1] == 0.0f) ? 0.0f : (v_scale / l_i[mt][1]);
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int d0 = w * 32 + dt * 16 + gid;
      const int d1 = d0 + 8;
      smem_o[m0][d0] = acc[dt][mt][0] * inv0;
      smem_o[m1][d0] = acc[dt][mt][1] * inv1;
      smem_o[m0][d1] = acc[dt][mt][2] * inv0;
      smem_o[m1][d1] = acc[dt][mt][3] * inv1;
    }
    if (w == 0 && gid == 0 && (!R::kPadded || m0 < R::kRows)) {
      const int tok0 = m0 / kGroup;
      const int tok1 = m1 / kGroup;
      const int h0 = kv_head * kGroup + (m0 - tok0 * kGroup);
      const int h1 = kv_head * kGroup + (m1 - tok1 * kGroup);
      const float lse0 = (l_i[mt][0] == 0.0f) ? kNegInf : (m_i[mt][0] + lg2_approx(l_i[mt][0]));
      const float lse1 = (l_i[mt][1] == 0.0f) ? kNegInf : (m_i[mt][1] + lg2_approx(l_i[mt][1]));
      LsePart[(static_cast<int64_t>(split) * num_tokens + (q_start + tok0)) * kHeads + h0] = lse0;
      LsePart[(static_cast<int64_t>(split) * num_tokens + (q_start + tok1)) * kHeads + h1] = lse1;
    }
  }
  __syncthreads();

#pragma unroll
  for (int step = 0; step < R::kOutSteps; ++step) {
    const int idx = tid + step * kThreads;
    const int m = idx >> 5;
    if (R::kPadded && m >= R::kRows) break;
    const int d4 = (idx & 31) << 2;
    const int tok = m / kGroup;
    const int head = kv_head * kGroup + (m - tok * kGroup);
    const int64_t part = (static_cast<int64_t>(split) * num_tokens + (q_start + tok)) * kHeads + head;
    *reinterpret_cast<float4*>(OPart + part * kHeadDim + d4) =
        *reinterpret_cast<const float4*>(&smem_o[m][d4]);
  }
