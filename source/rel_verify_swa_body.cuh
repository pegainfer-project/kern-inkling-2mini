// SPDX-License-Identifier: Apache-2.0
// Body of kern_attn_swa_verify_split{,_q10} in rel_verify_sm120.cu, included once per verify row count.
// Expects `using R = VerifyRows<QLEN>;` and the kernel parameters in scope. Kept out of a
// device function so each entry is optimised with its own __launch_bounds__ (identical QLEN=8 code).
  const int split = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tig = lane & 3;

  const int q_start = req * R::kQlen;
  const int line = Lines[req];
  const int seqlen_k = SeqLens[req];

  if (line <= 0 || seqlen_k <= 0) {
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
  const int k_min = (past - (kWindow - 1) > 0) ? (past - (kWindow - 1)) : 0;
  const int n_ring = (past > k_min) ? (past - k_min) : 0;
  const int n_ring_tiles = (n_ring + kBN - 1) / kBN;

  int tile_start = 0;
  int tile_count = 0;
  bool do_cur = false;
  if (split < ring_splits) {
    const int base_tiles = n_ring_tiles / ring_splits;
    const int rem_tiles = n_ring_tiles % ring_splits;
    tile_start = split * base_tiles + (split < rem_tiles ? split : rem_tiles);
    tile_count = base_tiles + (split < rem_tiles ? 1 : 0);
    do_cur = (ring_splits == num_splits) && (split == num_splits - 1);
  } else {
    do_cur = (split == num_splits - 1);
  }

  if (tile_count == 0 && !do_cur) {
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

  __shared__ VerifySmem<R::kM> smem;
  zero_pad_rel<R::kQlen>(smem.rel, tid);

  const uint8_t* ring_k_base = SeqState
      + static_cast<int64_t>(line) * kSeqStateBytes
      + static_cast<int64_t>(kv_head) * kSwaHeadRingBytes;
  const uint8_t* ring_v_base = ring_k_base + kSwaHalfVisitBytes;

  // Prefetch BOTH first ring K and V tiles into smem BEFORE griddepcontrol.wait (SeqState untouched by prologue!).
  int k0_first = 0;
  bool full_first = false;
  if (tile_count > 0) {
    k0_first = k_min + tile_start * kBN;
    full_first = (k0_first + kBN <= past) && (past + (R::kQlen - 1) - k0_first < kWindow);
    cp_async_ring_tile<false>(smem.k[0], ring_k_base, k0_first, past, tid, full_first);
    cp_async_ring_tile<true>(smem.v, ring_v_base, k0_first, past, tid, full_first);
    cp_async_commit();
  }

  // Wait for attn_prologue_swa_verify to finish writing Q, Rel, KCur, VCur.
  asm volatile("griddepcontrol.wait;" ::: "memory");

  // Kick off Rel_0 cp.async in parallel with direct Q register load (zero smem_q, zero prologue sync!).
  if (tile_count > 0) {
    cp_async_rel_tile<R::kQlen>(smem.rel, Rel, q_start, kv_head, past, k0_first, tid, full_first);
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
  const int rev0 = (kBN - 1) - k_local0;
  const int rev1 = (kBN - 1) - k_local1;

  // ---------------- Main Ring Loop (BN=64, hardware ldmatrix K/V + overlapped K+Rel / V) ----------------
  for (int it = 0; it < tile_count; ++it) {
    const int cur = it & 1;
    const int nxt = cur ^ 1;
    const int k0 = k_min + (tile_start + it) * kBN;
    const bool is_full_interior = (k0 + kBN <= past) && (past + (R::kQlen - 1) - k0 < kWindow);

    if (it == 0) {
      // K_0 + V_0 (started during prologue!) and Rel_0 are both in flight: wait for all.
      cp_async_wait<0>();
    } else {
      // Issue V_it while K_it + Rel_it finish and K_it @ Q^T runs!
      cp_async_ring_tile<true>(smem.v, ring_v_base, k0, past, tid, is_full_interior);
      cp_async_commit();
      cp_async_wait<1>();
    }
    __syncthreads();

    float s[R::kTiles][4];
    compute_kq_tile_ldm(s, smem.k[cur], qop, w, lane);

    const int k_abs0 = k0 + k_local0;
    const int k_abs1 = k0 + k_local1;

#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const int tok0 = m0 / kGroup;
      const int tok1 = m1 / kGroup;
      const int sh0 = ((past + tok0) - (k0 + kBN - 1)) & 7;
      const int sh1 = ((past + tok1) - (k0 + kBN - 1)) & 7;

      if (is_full_interior) {
        const float r00 = __bfloat162float(smem.rel[m0][rev0 + sh0]);
        const float r01 = __bfloat162float(smem.rel[m1][rev0 + sh1]);
        const float r10 = __bfloat162float(smem.rel[m0][rev1 + sh0]);
        const float r11 = __bfloat162float(smem.rel[m1][rev1 + sh1]);
        s[mt][0] = __fmaf_rn(s[mt][0], qk_scale, r00 * kLog2E);
        s[mt][1] = __fmaf_rn(s[mt][1], qk_scale, r01 * kLog2E);
        s[mt][2] = __fmaf_rn(s[mt][2], qk_scale, r10 * kLog2E);
        s[mt][3] = __fmaf_rn(s[mt][3], qk_scale, r11 * kLog2E);
      } else {
        const int dist00 = (past + tok0) - k_abs0;
        const int dist01 = (past + tok1) - k_abs0;
        const int dist10 = (past + tok0) - k_abs1;
        const int dist11 = (past + tok1) - k_abs1;
        const bool v00 = (k_abs0 >= 0) && (k_abs0 < past) && (dist00 >= 0) && (dist00 < kWindow);
        const bool v01 = (k_abs0 >= 0) && (k_abs0 < past) && (dist01 >= 0) && (dist01 < kWindow);
        const bool v10 = (k_abs1 >= 0) && (k_abs1 < past) && (dist10 >= 0) && (dist10 < kWindow);
        const bool v11 = (k_abs1 >= 0) && (k_abs1 < past) && (dist11 >= 0) && (dist11 < kWindow);
        s[mt][0] = v00 ? __fmaf_rn(s[mt][0], qk_scale, __bfloat162float(smem.rel[m0][rev0 + sh0]) * kLog2E) : kNegInf;
        s[mt][1] = v01 ? __fmaf_rn(s[mt][1], qk_scale, __bfloat162float(smem.rel[m1][rev0 + sh1]) * kLog2E) : kNegInf;
        s[mt][2] = v10 ? __fmaf_rn(s[mt][2], qk_scale, __bfloat162float(smem.rel[m0][rev1 + sh0]) * kLog2E) : kNegInf;
        s[mt][3] = v11 ? __fmaf_rn(s[mt][3], qk_scale, __bfloat162float(smem.rel[m1][rev1 + sh1]) * kLog2E) : kNegInf;
      }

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

    if (it + 1 < tile_count) {
      const int k0_nxt = k_min + (tile_start + it + 1) * kBN;
      const bool full_nxt = (k0_nxt + kBN <= past) && (past + (R::kQlen - 1) - k0_nxt < kWindow);
      cp_async_ring_tile<false>(smem.k[nxt], ring_k_base, k0_nxt, past, tid, full_nxt);
      cp_async_rel_tile<R::kQlen>(smem.rel, Rel, q_start, kv_head, past, k0_nxt, tid, full_nxt);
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

    if (it + 1 < tile_count || do_cur) {
      __syncthreads();
    }
  }

  // ---------------- QLEN-key Cur Micro-Tile (16 key rows, ldmatrix K/V!) ----------------
  static_assert(R::kQlen <= 16, "cur micro-tile holds at most 16 keys");
  if (do_cur) {
    const int r = tid >> 3;          // 0..15
    const int c16 = tid & 7;         // 0..7
    const int col_byte = c16 << 4;
    const int sw = swiz_c16(r, c16);
    if (r < R::kQlen) {
      const int k_real = past + r;
      const bool valid_k = (k_real >= 0 && k_real < seqlen_k);
      const int64_t cur_off = (static_cast<int64_t>(q_start + r) * kKvHeads + kv_head) * kHeadDim + col_byte;
      cp_async_cg_16_pred(&smem.k[0][r * 8 + sw], KCur + cur_off, valid_k ? 16 : 0);
      cp_async_cg_16_pred(&smem.v[r * 8 + sw], VCur + cur_off, valid_k ? 16 : 0);
    } else {
      smem.k[0][r * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
      smem.v[r * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (R::kQlen <= 8) {
      if (tid < R::kRows) {
        const int tok = tid / kGroup;
        const int head = kv_head * kGroup + (tid - tok * kGroup);
        const int64_t row_off = static_cast<int64_t>(q_start + tok) * (kHeads * kRelExtent)
                              + static_cast<int64_t>(head) * kRelExtent;
        cp_async_cg_16(&smem.rel[tid][0], Rel + row_off);
      }
    } else {
      if (tid < R::kRows * 2) {
        const int m = tid >> 1;
        const int chunk = tid & 1;
        const int tok = m / kGroup;
        const int head = kv_head * kGroup + (m - tok * kGroup);
        const int64_t row_off = static_cast<int64_t>(q_start + tok) * (kHeads * kRelExtent)
                              + static_cast<int64_t>(head) * kRelExtent + (chunk << 3);
        cp_async_cg_16(&smem.rel[m][chunk << 3], Rel + row_off);
      }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    if (w == 0) {
      float s[R::kTiles][4];
      compute_kq_tile_ldm(s, smem.k[0], qop, 0, lane);

      const int k_real = past + gid;
      const bool k_ok = (k_real >= 0 && k_real < seqlen_k);
#pragma unroll
      for (int mt = 0; mt < R::kTiles; ++mt) {
        const int m0 = mt * 8 + tig * 2;
        const int m1 = m0 + 1;
        const int d0 = (m0 / kGroup) - gid;
        const int d1 = (m1 / kGroup) - gid;
        const bool v0 = k_ok && (d0 >= 0);
        const bool v1 = k_ok && (d1 >= 0);
        const float r0 = v0 ? __bfloat162float(smem.rel[m0][d0]) : 0.0f;
        const float r1 = v1 ? __bfloat162float(smem.rel[m1][d1]) : 0.0f;
        const float s0 = v0 ? __fmaf_rn(s[mt][0], qk_scale, r0 * kLog2E) : kNegInf;
        const float s1 = v1 ? __fmaf_rn(s[mt][1], qk_scale, r1 * kLog2E) : kNegInf;

        if constexpr (R::kQlen <= 8) {
          const float tm0 = col_reduce_max8(s0);
          const float tm1 = col_reduce_max8(s1);
          const float mn0 = fmaxf(m_i[mt][0], tm0);
          const float mn1 = fmaxf(m_i[mt][1], tm1);
          const float ms0 = (mn0 == kNegInf) ? 0.0f : mn0;
          const float ms1 = (mn1 == kNegInf) ? 0.0f : mn1;

          const float p0 = ex2_approx(s0 - ms0);
          const float p1 = ex2_approx(s1 - ms1);
          const float sum0 = col_reduce_sum8(p0);
          const float sum1 = col_reduce_sum8(p1);

          if (gid == 0) {
            smem.m[0][m0] = tm0;
            smem.m[0][m1] = tm1;
            smem.l[0][m0] = sum0;
            smem.l[0][m1] = sum1;
          }
          smem.p[m0][gid] = __float2bfloat16_rn(p0);
          smem.p[m1][gid] = __float2bfloat16_rn(p1);
          smem.p[m0][gid + 8] = __float2bfloat16_rn(0.0f);
          smem.p[m1][gid + 8] = __float2bfloat16_rn(0.0f);
        } else {
          const int kb = gid + 8;
          const int kb_real = past + kb;
          const bool kb_ok = (kb < R::kQlen) && (kb_real >= 0) && (kb_real < seqlen_k);
          const int e0 = (m0 / kGroup) - kb;
          const int e1 = (m1 / kGroup) - kb;
          const bool u0 = kb_ok && (e0 >= 0);
          const bool u1 = kb_ok && (e1 >= 0);
          const float t0 = u0 ? __fmaf_rn(s[mt][2], qk_scale, __bfloat162float(smem.rel[m0][e0]) * kLog2E) : kNegInf;
          const float t1 = u1 ? __fmaf_rn(s[mt][3], qk_scale, __bfloat162float(smem.rel[m1][e1]) * kLog2E) : kNegInf;

          const float tm0 = col_reduce_max8(fmaxf(s0, t0));
          const float tm1 = col_reduce_max8(fmaxf(s1, t1));
          const float mn0 = fmaxf(m_i[mt][0], tm0);
          const float mn1 = fmaxf(m_i[mt][1], tm1);
          const float ms0 = (mn0 == kNegInf) ? 0.0f : mn0;
          const float ms1 = (mn1 == kNegInf) ? 0.0f : mn1;

          const float p0 = ex2_approx(s0 - ms0);
          const float p1 = ex2_approx(s1 - ms1);
          const float q0 = ex2_approx(t0 - ms0);
          const float q1 = ex2_approx(t1 - ms1);
          const float sum0 = col_reduce_sum8(p0 + q0);
          const float sum1 = col_reduce_sum8(p1 + q1);

          if (gid == 0) {
            smem.m[0][m0] = tm0;
            smem.m[0][m1] = tm1;
            smem.l[0][m0] = sum0;
            smem.l[0][m1] = sum1;
          }
          smem.p[m0][gid] = __float2bfloat16_rn(p0);
          smem.p[m1][gid] = __float2bfloat16_rn(p1);
          smem.p[m0][kb] = __float2bfloat16_rn(q0);
          smem.p[m1][kb] = __float2bfloat16_rn(q1);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < R::kTiles; ++mt) {
      const int m0 = mt * 8 + tig * 2;
      const int m1 = m0 + 1;
      const float tm0 = smem.m[0][m0];
      const float tm1 = smem.m[0][m1];
      const float sum0 = smem.l[0][m0];
      const float sum1 = smem.l[0][m1];
      const float mn0 = fmaxf(m_i[mt][0], tm0);
      const float mn1 = fmaxf(m_i[mt][1], tm1);
      const float ms0 = (mn0 == kNegInf) ? 0.0f : mn0;
      const float ms1 = (mn1 == kNegInf) ? 0.0f : mn1;
      const float a0 = ex2_approx(m_i[mt][0] - ms0);
      const float a1 = ex2_approx(m_i[mt][1] - ms1);
      m_i[mt][0] = mn0;
      m_i[mt][1] = mn1;
      l_i[mt][0] = __fmaf_rn(l_i[mt][0], a0, sum0);
      l_i[mt][1] = __fmaf_rn(l_i[mt][1], a1, sum1);
#pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        acc[dt][mt][0] *= a0;
        acc[dt][mt][1] *= a1;
        acc[dt][mt][2] *= a0;
        acc[dt][mt][3] *= a1;
      }
    }
    compute_vp_tile_ldm<1>(acc, smem.v, smem.p, w, lane, gid, tig);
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
