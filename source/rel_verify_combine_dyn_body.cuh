// SPDX-License-Identifier: Apache-2.0
// Body of kern_attn_verify_combine_dyn{,_q10} in rel_verify_sm120.cu, included once per verify row count.
// Expects `using R = VerifyRows<QLEN>;` and the kernel parameters in scope. Kept out of a
// device function so each entry is optimised with its own __launch_bounds__ (identical QLEN=8 code).
  const int64_t row = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int d4 = lane << 2;

  __shared__ int sh_sp[8];
  __shared__ int sh_np[8];

  const int seqs = seqs_of<R::kQlen>(num_tokens);
  const int req = (R::kQlen == 8) ? static_cast<int>(row >> 3) : static_cast<int>(row / R::kQlen);
  int ns = total_splits;
  if (seqs <= 1) {
    ns = (SeqLens[0] > 0) ? total_splits : 0;
  } else if (seqs > 8) {
    ns = seq_splits(seq_pages(SeqLens, req), split_budget(SeqLens, seqs, total_splits));
  } else {
    if (lane == 0) {
      compute_dyn_splits_smem(SeqLens, seqs, total_splits, sh_sp, sh_np);
    }
    __syncwarp();
    ns = sh_sp[req];
  }

  // Preload Gate and Sink BEFORE griddepcontrol.wait!
  const uint2 gate_raw = *reinterpret_cast<const uint2*>(
      Gate + row * stride_gate + head * kHeadDim + d4);
  const bf16* g_bf = reinterpret_cast<const bf16*>(&gate_raw);
  const float g0 = __bfloat162float(g_bf[0]);
  const float g1 = __bfloat162float(g_bf[1]);
  const float g2 = __bfloat162float(g_bf[2]);
  const float g3 = __bfloat162float(g_bf[3]);
  const float sink_val = __bfloat162float(Sink[row * stride_sink + head]);

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  bf16* dst = Y + row * (kHeads * kHeadDim) + head * kHeadDim + d4;
  if (ns <= 0) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    return;
  }

  const int64_t base_row_head = row * kHeads + head;
  const int64_t split_stride = static_cast<int64_t>(num_tokens) * kHeads;

  const float lse_s = (lane < ns)
      ? LsePart[static_cast<int64_t>(lane) * split_stride + base_row_head]
      : kNegInf;
  const float lse_s1 = ((lane + 32) < ns)
      ? LsePart[static_cast<int64_t>(lane + 32) * split_stride + base_row_head]
      : kNegInf;
  float lse_max = fmaxf(lse_s, lse_s1);
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, off));
  }

  if (lse_max == kNegInf) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    return;
  }

  const float w_lane = (lane < ns) ? ex2_approx(lse_s - lse_max) : 0.0f;
  const float w_lane1 = ((lane + 32) < ns) ? ex2_approx(lse_s1 - lse_max) : 0.0f;
  float w_sum = w_lane + w_lane1;
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
  }

  if (w_sum == 0.0f) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    return;
  }

  const float inv_w_sum = 1.0f / w_sum;
  const float wn0 = w_lane * inv_w_sum;
  const float wn1 = w_lane1 * inv_w_sum;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  accum_active_splits_4x(
      o0, o1, o2, o3, __ballot_sync(0xffffffffu, w_lane > 0.0f),
      wn0, 0, OPart, split_stride, base_row_head, d4);
  if (ns > 32) {
    accum_active_splits_4x(
        o0, o1, o2, o3, __ballot_sync(0xffffffffu, w_lane1 > 0.0f),
        wn1, 32, OPart, split_stride, base_row_head, d4);
  }

  const float lse_nat = (lg2_approx(w_sum) + lse_max) * kLn2;
  const float sink_scale = sigmoid_fast(lse_nat - sink_val);

  uint2 out_raw;
  bf16* out_bf = reinterpret_cast<bf16*>(&out_raw);
  out_bf[0] = __float2bfloat16_rn(o0 * sigmoid_fast(g0) * sink_scale);
  out_bf[1] = __float2bfloat16_rn(o1 * sigmoid_fast(g1) * sink_scale);
  out_bf[2] = __float2bfloat16_rn(o2 * sigmoid_fast(g2) * sink_scale);
  out_bf[3] = __float2bfloat16_rn(o3 * sigmoid_fast(g3) * sink_scale);
  *reinterpret_cast<uint2*>(dst) = out_raw;
