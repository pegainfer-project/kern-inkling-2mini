#!/usr/bin/env python3
"""Assemble complete schema-v7 `model.json`, `kern.toml`, and `kernels/` bundle for Inkling-2-Mini."""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import attn_manifest  # noqa: E402
from arch import SHARED_MEM, SMS  # noqa: E402
import dspark_manifest  # noqa: E402
import loop_manifest  # noqa: E402
import moe_manifest  # noqa: E402
from arch import BUILD_DIR  # noqa: E402

DEFAULT_CHECKPOINT = Path(os.environ.get("KERN_WEIGHTS", ROOT.parent / "weights" / "Inkling-2-Mini"))
DEFAULT_KERNELS = BUILD_DIR
DEFAULT_OUT = ROOT / "out" / "inkling-2-mini"
DEFAULT_KV_SCALES = ROOT / "results" / "kv-scales.json"

H = loop_manifest.H  # 2304
VOCAB = loop_manifest.VOCAB  # 201024
UNPADDED_VOCAB = loop_manifest.UNPADDED_VOCAB  # 200058
TOPK_CAP = 256  # kCap in source/teacher_topk.cu
EPS = loop_manifest.EPS  # 1e-6


def _b(name: str, offset: int = 0) -> dict[str, Any]:
    return {"buf": name, "offset": offset} if offset else {"buf": name}


def _i32(v: int) -> dict[str, int]:
    return {"i32": int(v)}


def _i64(v: int) -> dict[str, int]:
    return {"i64": int(v)}


def _f32(v: float) -> dict[str, float]:
    return {"f32": float(v)}


def _load_kv_scales(path: Path | None) -> dict[str, dict[str, float]]:
    if path is not None and path.exists():
        return json.loads(path.read_text())
    k_fallback = 22.627416997969522 / 448.0
    v_fallback = 11.313708498984761 / 448.0
    return {
        str(v): {"k": k_fallback, "v": v_fallback}
        for v in range(loop_manifest.NUM_LOGICAL_VISITS)
    }


def _register_attn_sconv_buffers(buffers: dict[str, Any]) -> None:
    def buf(name: str, dtype: str, shape: list[Any], kind: str = "workspace", **extra: Any) -> None:
        if name not in buffers:
            buffers[name] = {"dtype": dtype, "shape": shape, "kind": kind, **extra}

    def weight(name: str, shape: list[int], tensor: str) -> None:
        buf(name, "bf16", shape, "weight", bind=[{"tensor": tensor}])

    def weight_concat(name: str, shape: list[int], tensors: list[str]) -> None:
        buf(name, "bf16", shape, "weight", bind=[{"tensor": t} for t in tensors])

    # Attention / sconv / MoE / verify workspaces
    # - decode/round use fused `attn.qrgskv` (stride 8600 on SWA pass0, 6552 on SWA pass>0 & Full)
    # - prefill slices the same multi-segment weight buffers into separate `attn.{q,r,gate,sink,k,v}`
    #   to preserve bit-exact cuBLASLt prefill reduction order (zero KV-cache/e2e drift).
    buf("attn.qrgskv", "bf16", ["tokens", 8600])
    buf("attn.q", "bf16", ["tokens", 3072])
    buf("attn.r", "bf16", ["tokens", 384])
    buf("attn.gate", "bf16", ["tokens", 3072])
    buf("attn.sink", "bf16", ["tokens", 24])
    buf("attn.k", "bf16", ["tokens", 1024])
    buf("attn.v", "bf16", ["tokens", 1024])
    buf("attn.proj", "bf16", ["tokens", H])
    buf("moe_out", "bf16", ["tokens", H])
    buf("d.verify_logits", "f32", ["tokens", VOCAB])

    # Per-layer attention + sconv weights (24 physical layers)
    for p in range(loop_manifest.NUM_PHYSICAL_LAYERS):
        pfx = f"model.llm.layers.{p}"
        qrgs_tensors = [
            f"{pfx}.attn.wq_du.weight",
            f"{pfx}.attn.wr_du.weight",
            f"{pfx}.attn.gate_attn.weight",
            f"{pfx}.attn.attn_sink_proj.weight",
        ]
        if p in loop_manifest.FULL_LAYERS:
            weight_concat(f"{pfx}.attn.wqrgs.weight", [6552, H], qrgs_tensors)
            weight(f"{pfx}.attn.wk_dv.weight", [1024, H], f"{pfx}.attn.wk_dv.weight")
            weight(f"{pfx}.attn.wv_dv.weight", [1024, H], f"{pfx}.attn.wv_dv.weight")
        else:
            # SWA layers bind all 6 projections contiguously; pass_idx==0 uses all 8600 rows in one GEMM,
            # while pass_idx>0 slices [0:6552], [6552:7576], [7576:8600] with zero weight duplication.
            weight_concat(
                f"{pfx}.attn.wqrgskv.weight",
                [8600, H],
                [*qrgs_tensors, f"{pfx}.attn.wk_dv.weight", f"{pfx}.attn.wv_dv.weight"],
            )
        weight(f"{pfx}.attn.wo_ud.weight", [H, 3072], f"{pfx}.attn.wo_ud.weight")
        weight(f"{pfx}.attn.q_l2_clip.scale", [24, 128], f"{pfx}.attn.q_l2_clip.scale")
        weight(f"{pfx}.attn.rel_l2_clip.scale", [24, 16], f"{pfx}.attn.rel_l2_clip.scale")
        weight(f"{pfx}.attn.rel_logits_proj.proj", [16, 1024], f"{pfx}.attn.rel_logits_proj.proj")
        weight(f"{pfx}.attn_sconv.weight", [H, 4], f"{pfx}.attn_sconv.weight")
        weight(f"{pfx}.mlp_sconv.weight", [H, 4], f"{pfx}.mlp_sconv.weight")
        if p in loop_manifest.FULL_LAYERS:
            for st in ("k", "v"):
                weight(f"{pfx}.attn.{st}_sconv.static_w", [4, 1024], f"{pfx}.attn.{st}_sconv.static_w")
                weight(f"{pfx}.attn.{st}_sconv.weight_proj", [32, H], f"{pfx}.attn.{st}_sconv.weight_proj")
        else:
            for st in ("k", "v"):
                weight(f"{pfx}.attn.{st}_sconv.weight", [1024, 4], f"{pfx}.attn.{st}_sconv.weight")


def build_manifest(
    kernels_dir: Path,
    kv_scales: dict[str, dict[str, float]],
    *,
    max_seqs: int = 8,
    chunk: int = 2048,
    context: int = 1048640,
    page_columns: int = 16385,
    dspark_k_scale: float = 1.0,
    dspark_v_scale: float = 1.0,
    sms: int = SMS,
    shared_mem: int = SHARED_MEM,
    tc_bulk_keys: int = attn_manifest.TC_BULK_KEYS,
    teacher_k: int = 0,
    block_size: int = dspark_manifest.DSPARK_BLOCK_SIZE,
    rs_verify: bool = True,
    max_rows: int = 0,
) -> dict[str, Any]:
    max_tokens = max(chunk, max_seqs * max(block_size, max_rows))
    target_sm = {"sms": sms}
    sampling_target = {"sms": sms, "shared_mem": shared_mem}

    modules: dict[str, Any] = {}
    states: dict[str, Any] = {}
    buffers: dict[str, Any] = {}
    ops: dict[str, Any] = {}

    m: dict[str, Any] = {
        "schema_version": 7,
        "model": "inkling-2-mini",
        "chat": {"tool_parser": "inkling"},
        "vars": {
            "tokens": {"max": max_tokens, "axis": "rows"},
            "seqs": {"max": max_seqs, "axis": "groups"},
        },
        "states": states,
        "buffers": buffers,
        "modules": modules,
        "ops": ops,
        "programs": {},
    }

    # 1. Register modules
    loop_manifest.register_modules(modules, kernels_dir)
    moe_meta = moe_manifest.register_modules(modules, kernels_dir)
    dsl = attn_manifest.register_modules(modules, kernels_dir, block_size=block_size)

    # 2. Register states
    attn_manifest.register_states(states)

    # 3. Register shared & per-module buffers
    loop_manifest.register_buffers(
        buffers,
        max_seqs=max_seqs,
        max_tokens=max_tokens,
        include_aux=True,
        token_axis="tokens",
    )
    layer_weights = moe_manifest.register_buffers(
        buffers,
        max_seqs=max_seqs,
        max_tokens=max_tokens,
        token_axis="tokens",
    )
    attn_manifest.register_buffers(
        buffers,
        max_seqs=max_seqs,
        chunk=chunk,
        context=context,
        page_columns=page_columns,
        block_size=block_size,
    )

    buffers["token_ids"] = {
        "dtype": "i64",
        "shape": ["tokens"],
        "kind": "input",
        "fill": "token",
        "domain": {"min": 0, "max": UNPADDED_VOCAB - 1},
    }
    buffers["slots"] = {
        "dtype": "i32",
        "shape": ["tokens"],
        "kind": "input",
        "fill": "slot",
        "domain": {"index_into": "kv"},
    }
    buffers.update(dspark_manifest.sampling_fills())
    _register_attn_sconv_buffers(buffers)

    # 4. Register ops
    loop_manifest.register_ops(
        ops,
        modules,
        max_seqs=max_seqs,
        max_tokens=max_tokens,
        target_sm=target_sm,
        include_sample_copy=False,
    )
    moe_manifest.register_ops(
        ops,
        modules,
        moe_meta,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        target_sm=target_sm,
        token_axis="tokens",
    )
    attn_manifest.register_ops(
        ops,
        dsl,
        max_seqs=max_seqs,
        page_columns=page_columns,
        max_tokens=max_tokens,
        context=context,
        tc_bulk_keys=tc_bulk_keys,
        block_size=block_size,
        sms=sms,
    )

    layout = dspark_manifest.DsparkTargetLayout(
        page_size=64,
        page_columns=page_columns,
        kv_state="kv",
        num_kv_splits=16,
        target_embed_buf="w.embed",
        target_embed_norm_buf="w.embed_norm",
        target_lm_head_buf="w.unembed",
        target_verify_logits_buf="d.verify_logits",
        target_verify_logits_dtype="f32",
        taps_buf="aux_hidden",
        seq_state_name="seq_state",
        seq_lines_buf="seq_state.lines",
        max_seqs=max_seqs,
        valid_buf="valid",
        dspark_k_scale=dspark_k_scale,
        dspark_v_scale=dspark_v_scale,
        block_size=block_size,
        rs_verify=rs_verify,
    )
    loaded = dspark_manifest.register_ops(
        m,
        kernels_dir,
        layout,
        sampling_target,
        register_target_commit_ops=False,
    )
    ops["sample"] = dspark_manifest.sampling_op(
        VOCAB,
        max_seqs,
        loaded["spec"]["sampling"],
        sampling_target,
        logits_dtype="f32",
        axis_var="seqs",
    )

    # 5. Derive program
    derive_calls: list[dict[str, Any]] = []
    loop_manifest.emit_derive_calls(buffers, ops, derive_calls)
    moe_manifest.emit_derive_calls(buffers, derive_calls)
    scales = attn_manifest.emit_load_calls(derive_calls, kv_scales, ops, buffers)
    derive_calls.extend(dspark_manifest.emit_derive_calls(m, layout))
    m["programs"]["derive"] = {"derive": True, "calls": derive_calls}

    # 6. Shared 48-visit target body builder
    def build_target_body(mode: str) -> list[dict[str, Any]]:
        m1_mode = "decode" if mode == "decode_batch" else mode
        t_var = "seqs" if mode == "decode_batch" else "tokens"
        tau_op = "attn_log_tau_decode" if mode == "decode_batch" else "attn_log_tau"
        calls: list[dict[str, Any]] = [
            {
                "label": "attn.log_tau",
                "op": tau_op,
                "args": [_b("positions"), _b("attn.tau"), {"var": t_var}],
            }
        ]
        calls.extend(
            loop_manifest.emit_pre_loop_calls(
                token_ids_buf="d.verify_ids" if mode == "round" else "token_ids"
            )
        )

        for v, phys, _phase, pass_idx in loop_manifest.visit_schedule():
            pre_attn, pre_mlp, post_mlp = loop_manifest.emit_layer_calls(
                v,
                phys,
                pass_idx,
                max_tokens,
                mode=m1_mode,
                capture_aux=True,
                aux_buf="aux_hidden",
            )
            calls.extend(pre_attn)

            x_q = _b("x_qkv", 0)
            if pass_idx > 0 or phys in loop_manifest.FULL_LAYERS:
                x_k = _b("x_qkv", max_tokens * H * 2)
                x_v = _b("x_qkv", 2 * max_tokens * H * 2)
            else:
                x_k = x_q
                x_v = x_q

            pfx = f"model.llm.layers.{phys}"
            is_full = phys in loop_manifest.FULL_LAYERS
            w_qrgs_name = f"{pfx}.attn.wqrgs.weight" if is_full else f"{pfx}.attn.wqrgskv.weight"
            if is_full:
                w_k = _b(f"{pfx}.attn.wk_dv.weight")
                w_v = _b(f"{pfx}.attn.wv_dv.weight")
            else:
                w_k = _b(w_qrgs_name, 6552 * H * 2)
                w_v = _b(w_qrgs_name, 7576 * H * 2)

            if mode == "prefill":
                # Prefill slices the concatenated weight buffers at exact projection offsets to
                # keep cuBLASLt reduction order 100% bit-identical with zero weight duplication.
                calls.extend(
                    [
                        {
                            "label": f"v{v}.q_proj",
                            "op": "m3_gemm_bf16",
                            "args": [x_q, _b(w_qrgs_name, 0), _b("attn.q"), {"var": t_var}, _i32(3072), _i32(H)],
                        },
                        {
                            "label": f"v{v}.r_proj",
                            "op": "m3_gemm_bf16",
                            "args": [x_q, _b(w_qrgs_name, 3072 * H * 2), _b("attn.r"), {"var": t_var}, _i32(384), _i32(H)],
                        },
                        {
                            "label": f"v{v}.k_proj",
                            "op": "m3_gemm_bf16",
                            "args": [x_k, w_k, _b("attn.k"), {"var": t_var}, _i32(1024), _i32(H)],
                        },
                        {
                            "label": f"v{v}.v_proj",
                            "op": "m3_gemm_bf16",
                            "args": [x_v, w_v, _b("attn.v"), {"var": t_var}, _i32(1024), _i32(H)],
                        },
                        {
                            "label": f"v{v}.gate_proj",
                            "op": "m3_gemm_bf16",
                            "args": [x_q, _b(w_qrgs_name, 3456 * H * 2), _b("attn.gate"), {"var": t_var}, _i32(3072), _i32(H)],
                        },
                        {
                            "label": f"v{v}.sink_proj",
                            "op": "m3_gemm_bf16",
                            "args": [x_q, _b(w_qrgs_name, 6528 * H * 2), _b("attn.sink"), {"var": t_var}, _i32(24), _i32(H)],
                        },
                    ]
                )
                q_in, r_in, gate_in, sink_in = _b("attn.q"), _b("attn.r"), _b("attn.gate"), _b("attn.sink")
                stride_q, stride_r, stride_gate, stride_sink = 3072, 384, 3072, 24
                k_in, v_in, kv_stride = _b("attn.k"), _b("attn.v"), 1024
            elif pass_idx == 0 and not is_full:
                # All 6 projections share x_q -> single [8600, H] GEMM into attn.qrgskv.
                calls.append(
                    {
                        "label": f"v{v}.qrgskv_proj",
                        "op": "m3_gemm_bf16_qrgskv",
                        "args": [x_q, _b(w_qrgs_name), _b("attn.qrgskv"), {"var": t_var}, _i32(8600), _i32(H)],
                    }
                )
                q_in = _b("attn.qrgskv", 0)
                r_in = _b("attn.qrgskv", 3072 * 2)
                gate_in = _b("attn.qrgskv", 3456 * 2)
                sink_in = _b("attn.qrgskv", 6528 * 2)
                stride_q = stride_r = stride_gate = stride_sink = 8600
                k_in = _b("attn.qrgskv", 6552 * 2)
                v_in = _b("attn.qrgskv", 7576 * 2)
                kv_stride = 8600
            else:
                calls.extend(
                    [
                        {
                            "label": f"v{v}.qrgs_proj",
                            "op": "m3_gemm_bf16_qrgs",
                            "args": [x_q, _b(w_qrgs_name, 0), _b("attn.qrgskv"), {"var": t_var}, _i32(6552), _i32(H)],
                        },
                        {
                            "label": f"v{v}.kv_proj",
                            "op": "m3_gemm_bf16_pair",
                            "args": [
                                x_k, w_k, _b("attn.k"),
                                x_v, w_v, _b("attn.v"),
                                {"var": t_var}, _i32(1024), _i32(H),
                            ],
                        },
                    ]
                )
                q_in = _b("attn.qrgskv", 0)
                r_in = _b("attn.qrgskv", 3072 * 2)
                gate_in = _b("attn.qrgskv", 3456 * 2)
                sink_in = _b("attn.qrgskv", 6528 * 2)
                stride_q = stride_r = stride_gate = stride_sink = 6552
                k_in, v_in, kv_stride = _b("attn.k"), _b("attn.v"), 1024

            attn_manifest.emit_sconv_kv(
                calls,
                mode,
                v,
                phys,
                k_in,
                v_in,
                x_k,
                x_v,
                _b("sconv.k_out"),
                _b("sconv.v_out"),
                stride_k=kv_stride,
                stride_v=kv_stride,
                max_seqs=max_seqs,
                block_size=block_size,
            )

            ks_v, vs_v = scales[v]
            attn_manifest.emit_layer_calls(
                calls,
                mode,
                v,
                phys,
                q_in,
                r_in,
                _b("sconv.k_out"),
                _b("sconv.v_out"),
                gate_in,
                sink_in,
                _b("attn.out"),
                ks_v,
                vs_v,
                stride_q=stride_q,
                stride_r=stride_r,
                stride_gate=stride_gate,
                stride_sink=stride_sink,
                max_seqs=max_seqs,
                block_size=block_size,
            )

            calls.append(
                {
                    "label": f"v{v}.o_proj",
                    "op": "m3_gemm_bf16_oproj",
                    "args": [_b("attn.out"), _b(f"{pfx}.attn.wo_ud.weight"), _b("attn.proj"), {"var": t_var}, _i32(H), _i32(3072)],
                }
            )
            attn_manifest.emit_sconv_attn(
                calls,
                mode,
                v,
                phys,
                _b("attn.proj"),
                _b("attn_out"),
                max_seqs=max_seqs,
                block_size=block_size,
            )

            calls.extend(pre_mlp)
            fuse_combine_sconv = (mode == "round")
            calls.extend(
                moe_manifest.emit_moe_layer_calls(
                    mode,
                    v,
                    phys,
                    layer_weights,
                    "x_mlp",
                    "moe_out",
                    skip_combine=fuse_combine_sconv,
                )
            )
            attn_manifest.emit_sconv_mlp(
                calls,
                mode,
                v,
                phys,
                _b("moe_out"),
                _b("partial"),
                _b("attn_out"),
                _b("partial"),
                max_seqs=max_seqs,
                block_size=block_size,
                fused_moe=(_b("moe.w2_out_bf16"), _b("moe.src2dst")) if fuse_combine_sconv else None,
            )
            if v == 5:
                calls.append(post_mlp[-1])

        return calls

    sample_call = {
        "label": "sample",
        "op": "sample",
        "args": [
            _b("logits"),
            _b("lengths"),
            _b("temperature"),
            _b("top_k"),
            _b("top_p"),
            _b("min_p"),
            _b("seed"),
            _b("next_token"),
            {"var": "seqs"},
        ],
    }

    # 7. Prefill program (groups=1, rows=tokens); a teacher bundle's prefill is the teacher forward
    if teacher_k:
        pre_calls = build_target_body("prefill") + emit_teacher_calls(m, kernels_dir, max_tokens, teacher_k)
    else:
        _, pre_tail = dspark_manifest.emit_prefill_capture(m, layout, taps_buf="aux_hidden")
        pre_calls = build_target_body("prefill")
        pre_calls.extend(
            loop_manifest.emit_post_loop_calls(
                max_tokens,
                mode="prefill",
                capture_aux=True,
                aux_buf="aux_hidden",
                sampling_hook=[sample_call],
            )
        )
        pre_calls.extend(pre_tail)
    m["programs"]["prefill"] = {"batch": {"groups": 1, "rows": "tokens"}, "calls": pre_calls}

    # 8. Decode program (groups=max_seqs, rows=1, graph=true)
    _, dec_tail = dspark_manifest.emit_decode_capture(m, layout, taps_buf="aux_hidden")
    dec_calls = build_target_body("decode_batch")
    dec_calls.extend(
        loop_manifest.emit_post_loop_calls(
            max_tokens,
            mode="decode",
            capture_aux=True,
            aux_buf="aux_hidden",
            sampling_hook=[sample_call],
        )
    )
    dec_calls.extend(dec_tail)
    m["programs"]["decode"] = {"batch": {"groups": max_seqs, "rows": 1}, "graph": True, "calls": dec_calls}

    # 9. Round program (groups=max_seqs, rows=block_size, graph=true)
    verify_calls = build_target_body("round")
    verify_calls.extend(
        [
            {
                "label": "final_attn_res_norm",
                "op": "attn_res_norm_bf16",
                "args": [
                    _b("stack"),
                    _b("partial"),
                    _b("c.output_q"),
                    _b("w.final_norm"),
                    _b("final_h"),
                    _i64(max_tokens * H),
                    _i64(max_tokens * H),
                    {"var": "tokens"},
                    _i32(H),
                    _i32(4),
                    _i32(1),
                    _f32(EPS),
                    _f32(EPS),
                ],
            },
            {
                "label": "v48.aux_tap_3",
                "op": "tap_bf16",
                "args": [_b("final_h"), _b("aux_hidden"), {"var": "tokens"}, _i32(H), _i32(4), _i32(3)],
            },
            {
                "label": "verify.unembed",
                "op": "unembed_f32",
                "args": [_b("final_h"), _b("w.unembed"), _b("d.verify_logits"), {"var": "tokens"}, _i32(VOCAB), _i32(H)],
            },
        ]
    )
    commit_calls: list[dict[str, Any]] = []
    attn_manifest.emit_sconv_spec_commit(commit_calls, accepted_buf="accepted")
    attn_manifest.emit_swa_spec_commit(commit_calls, accepted_buf="accepted")
    m["programs"]["round"] = dspark_manifest.emit_round_program(
        m,
        layout,
        verify_calls,
        target_commit_calls=commit_calls,
        taps_buf="aux_hidden",
    )

    return attn_manifest.prune_unused(m)


def emit_teacher_calls(m: dict[str, Any], kernels_dir: Path, max_tokens: int, k: int) -> list[dict[str, Any]]:
    """Every row of a prefill chunk as a distillation target: the four taps in `aux_hidden` and the
    full-vocab top-`k` of the sampling distribution (softcap, padded vocab masked, T=1) as
    `t.ids` / `t.logp` (log-softmax) / `t.mass` (probability the k ids cover)."""
    if not 1 <= k <= TOPK_CAP:
        raise ValueError(f"--teacher {k}: teacher_topk takes 1..={TOPK_CAP}")
    if VOCAB % 4:
        raise ValueError(f"vocab {VOCAB}: teacher_topk reads float4 rows")
    loop_manifest.register_modules(m["modules"], kernels_dir, ("teacher_topk",))
    m["buffers"].update(
        {
            "t.logits": {"dtype": "f32", "shape": ["tokens", VOCAB], "kind": "workspace"},
            "t.ids": {"dtype": "i32", "shape": ["tokens", k], "kind": "output"},
            "t.logp": {"dtype": "f32", "shape": ["tokens", k], "kind": "output"},
            "t.mass": {"dtype": "f32", "shape": ["tokens"], "kind": "output"},
        }
    )
    m["buffers"]["aux_hidden"]["kind"] = "output"
    rows = {"var": "tokens"}

    def launch(module: str, entry: str, params: list[str], grid: list[Any], block: int) -> dict[str, Any]:
        return {
            "params": params,
            "impl": {
                "launches": [
                    {
                        "module": module,
                        "entry": entry,
                        "params": params,
                        "grid": grid,
                        "block": [block, 1, 1],
                        "args": [{"param": j} for j in range(len(params))],
                    }
                ]
            },
        }

    m["ops"]["teacher_softcap_mask_f32"] = launch(
        "unembed_sample",
        "kern_softcap_tanh_mask_f32",
        ["inout buffer<f32>", "i32", "i32", "i32", "f32"],
        ["tokens", -(-VOCAB // 1024), 1],
        256,
    )
    m["ops"]["teacher_topk_f32"] = launch(
        "teacher_topk",
        "kern_teacher_topk_f32",
        ["in buffer<f32>", "out buffer<i32>", "out buffer<f32>", "out buffer<f32>", "i32", "i32", "i32"],
        ["tokens", 1, 1],
        1024,
    )
    return [
        {
            "label": "final_attn_res_norm",
            "op": "attn_res_norm_bf16",
            "args": [
                _b("stack"),
                _b("partial"),
                _b("c.output_q"),
                _b("w.final_norm"),
                _b("final_h"),
                _i64(max_tokens * H),
                _i64(max_tokens * H),
                rows,
                _i32(H),
                _i32(4),
                _i32(1),
                _f32(EPS),
                _f32(EPS),
            ],
        },
        {"label": "v48.aux_tap_3", "op": "tap_bf16", "args": [_b("final_h"), _b("aux_hidden"), rows, _i32(H), _i32(4), _i32(3)]},
        {
            "label": "teacher.unembed",
            "op": "unembed_f32",
            "args": [_b("final_h"), _b("w.unembed"), _b("t.logits"), rows, _i32(VOCAB), _i32(H)],
        },
        {
            "label": "teacher.softcap_mask",
            "op": "teacher_softcap_mask_f32",
            "args": [_b("t.logits"), rows, _i32(VOCAB), _i32(UNPADDED_VOCAB), _f32(loop_manifest.SOFTCAP)],
        },
        {
            "label": "teacher.topk",
            "op": "teacher_topk_f32",
            "args": [_b("t.logits"), _b("t.ids"), _b("t.logp"), _b("t.mass"), rows, _i32(VOCAB), _i32(k)],
        },
    ]


def _write_weights_overlay(
    checkpoint: Path,
    out_dir: Path,
    max_position_embeddings: int = 1048576,
) -> Path:
    """Create a symlinked weights overlay preserving 'inkling' in the path with 1M max_position_embeddings."""
    ckpt = checkpoint.resolve()
    overlay_dir = out_dir / "weights_inkling_1m"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    expected_entries = [
        entry
        for entry in sorted(ckpt.iterdir(), key=lambda p: p.name)
        if not entry.name.startswith(".")
    ]
    expected_names = {entry.name for entry in expected_entries}

    for existing in list(overlay_dir.iterdir()):
        if existing.name not in expected_names:
            if existing.is_symlink() or existing.is_file():
                existing.unlink()
            elif existing.is_dir():
                shutil.rmtree(existing)

    for entry in expected_entries:
        if entry.name == "config.json":
            continue
        dst = overlay_dir / entry.name
        if dst.is_symlink():
            if os.readlink(dst) == str(entry):
                continue
            dst.unlink()
        elif dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        os.symlink(entry, dst)

    cfg_src = ckpt / "config.json"
    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    resolved_max_pos = int(
        cfg.get("text_config", {}).get("model_max_length", max_position_embeddings)
    )
    cfg.setdefault("max_position_embeddings", resolved_max_pos)
    unpadded_vocab = cfg.get("text_config", {}).get("unpadded_vocab_size")
    if unpadded_vocab is not None:
        cfg.setdefault("vocab_size", int(unpadded_vocab))
    tmp_cfg = overlay_dir / ".config.json.tmp"
    tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp_cfg.replace(overlay_dir / "config.json")
    return overlay_dir


def write_bundle(
    manifest: dict[str, Any],
    kernels_src: Path,
    out_dir: Path,
    checkpoint: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_kernels = out_dir / "kernels"
    bundle_kernels.mkdir(parents=True, exist_ok=True)
    for item in manifest["modules"].values():
        src = kernels_src / item["source"]
        dst = bundle_kernels / item["source"]
        if not src.exists():
            raise FileNotFoundError(f"Missing kernel cubin: {src}")
        shutil.copyfile(src, dst)

    model_path = out_dir / "model.json"
    tmp_model = out_dir / ".model.json.tmp"
    tmp_model.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp_model.replace(model_path)

    overlay_dir = _write_weights_overlay(checkpoint, out_dir)
    overlay_rel = overlay_dir.name
    toml_lines = [
        "[targets.inkling_2_mini]",
        'manifest = "model.json"',
        'kernels = "kernels"',
        f'weights = ["{overlay_rel}"]',
        f'tokenizer = "{overlay_rel}/tokenizer.json"',
        "",
    ]
    (out_dir / "kern.toml").write_text("\n".join(toml_lines))


def with_round(wide: dict[str, Any], narrow: dict[str, Any], rows: int) -> dict[str, Any]:
    """`wide` plus `narrow`'s round as program `round_b{rows}`: one bundle a server steps with either.

    Both are built for the same `tokens` bound, so everything but the round matches. The narrow round
    gets its own `tokens` output and its own copy of every op that differs; its workspaces live in
    the wide round's (no larger, same dtype), and both write the one `count` output.
    """
    suf = f"_b{rows}"
    for k in ("schema_version", "model", "chat", "vars", "states"):
        if wide[k] != narrow[k]:
            raise ValueError(f"`{k}` differs between the rounds' manifests")
    for p in ("derive", "prefill", "decode"):
        if wide["programs"][p] != narrow["programs"][p]:
            raise ValueError(f"program `{p}` differs between the rounds' manifests")
    clash = {k for k in narrow["modules"] if k in wide["modules"] and narrow["modules"][k] != wide["modules"][k]}
    if clash:
        raise ValueError(f"modules {sorted(clash)} differ between the rounds' manifests")

    def buffer_name(name: str, b: dict[str, Any]) -> str:
        w = wide["buffers"][name]
        if b == w or b.get("fill") == "count":
            return name
        if b.get("fill") == "tokens":
            return name + suf
        if b["kind"] != "workspace" or b["dtype"] != w["dtype"] or len(b["shape"]) != len(w["shape"]):
            raise ValueError(f"buffer `{name}` differs between the rounds' manifests: {b} vs {w}")
        if not all(x == y or isinstance(x, int) and isinstance(y, int) and x <= y for x, y in zip(b["shape"], w["shape"])):
            raise ValueError(f"buffer `{name}` of the narrow round does not fit the wide one's: {b} vs {w}")
        return name

    bufs = {n: buffer_name(n, b) for n, b in narrow["buffers"].items()}
    ops = {n: n if o == wide["ops"].get(n) else n + suf for n, o in narrow["ops"].items()}

    def arg(a: Any) -> Any:
        return {**a, "buf": bufs[a["buf"]]} if isinstance(a, dict) and "buf" in a else a

    round_ = narrow["programs"]["round"]
    return {
        **wide,
        "modules": {**wide["modules"], **narrow["modules"]},
        "buffers": {
            **wide["buffers"],
            **{bufs[n]: b for n, b in narrow["buffers"].items() if bufs[n] != n},
        },
        "ops": {**wide["ops"], **{ops[n]: o for n, o in narrow["ops"].items() if ops[n] != n}},
        "programs": {
            **wide["programs"],
            f"round{suf}": {
                **round_,
                "calls": [{**c, "op": ops[c["op"]], "args": [arg(a) for a in c["args"]]} for c in round_["calls"]],
            },
        },
    }


def with_branch(m: dict[str, Any], rows: int, threshold: float) -> dict[str, Any]:
    """`m`'s wide round as one round that picks its width in the graph, for one sequence.

    The drafter runs at the wide round's rows through the narrow round's last draft; a kernel then sets
    `d.wide` when the product of those drafts' max q at T = 1 reaches `threshold`. Set, the round drafts on and
    verifies wide; unset, it verifies the narrow round's rows with the narrow round's calls, which see
    `tokens` and `lengths` at the narrow width. One sequence keeps both rounds' per-sequence rows at
    the same offsets.
    """
    first = rows - 1
    wide, narrow = m["programs"]["round"], m["programs"][f"round_b{rows}"]
    label = lambda calls: [c.get("label") for c in calls]
    ws = label(wide["calls"]).index(f"markov.s{first}.step")
    ns = label(narrow["calls"]).index(f"markov.s{first - 1}.fold_sample") + 1
    if label(wide["calls"])[:ws] != label(narrow["calls"])[:ns]:
        raise ValueError("the rounds' drafters differ before the narrow round's last draft")
    sided = [c.get("label") for c in wide["calls"][ws:] + narrow["calls"][ns:] if c.get("lane") or c.get("after")]
    if sided:
        raise ValueError(f"a branch runs on lane 0 alone; {sided[:3]} use lanes")
    fold = "dspark_markov_fold_fp8_rs_sample"
    op = m["ops"][fold]
    *partials, final = op["impl"]["launches"]
    lqmax, ps1 = len(op["params"]), len(op["params"]) + 1
    samples_q = [
        {
            **sample,
            "entry": sample["entry"].replace("_partial", "_qmax_partial", 1),
            "params": sample["params"][:14] + ["out buffer<f32>"] + sample["params"][14:],
            "args": sample["args"][:14] + [{"param": ps1}] + sample["args"][14:],
        }
        for sample in partials
    ]
    final_q = {
        **final,
        "entry": "kern_markov_rs_sample_final_qmax_pdl",
        "params": final["params"][:10] + ["out buffer<f32>", "in buffer<f32>"] + final["params"][10:],
        "args": final["args"][:10] + [{"param": lqmax}, {"param": ps1}] + final["args"][10:],
    }
    ops = {
        f"{fold}_qmax": {"params": op["params"] + ["out buffer<f32>"] * 2, "impl": {"launches": [*samples_q, final_q]}},
        "dspark_decide": {
            "params": ["in buffer<f32>", "in buffer<i32>", "out buffer<i32>", "out buffer<i32>", "i32", "i32", "i32", "f32", "i32"],
            "impl": {"launches": [{"module": final["module"], "entry": "kern_dspark_decide_pdl", "grid": [1, 1, 1], "block": [32, 1, 1], "pdl": True}]},
        },
    }
    buffers = {
        "d.rs.lqmax": m["buffers"]["d.rs.logq"],
        "d.rs.ps1": m["buffers"]["d.rs.ps"],
        "d.lengths_narrow": {k: v for k, v in m["buffers"]["lengths"].items() if k != "fill"} | {"kind": "workspace"},
        "d.wide": {"dtype": "i32", "shape": [1], "kind": "workspace"},
    }
    steps = next(c for c in wide["calls"] if c["op"] == fold)["args"][-1]["i32"]
    head = [
        {**c, "op": f"{fold}_qmax", "args": c["args"] + [{"buf": "d.rs.lqmax"}, {"buf": "d.rs.ps1"}]} if c["op"] == fold else c
        for c in wide["calls"][:ws]
    ]
    decide = {
        "label": "dspark.decide",
        "op": "dspark_decide",
        "args": [
            {"buf": "d.rs.lqmax"}, {"buf": "lengths"}, {"buf": "d.lengths_narrow"}, {"buf": "d.wide"},
            {"var": "seqs"}, {"i32": steps}, {"i32": first}, {"f32": math.log(threshold)},
            {"i32": wide["batch"]["rows"] - rows},
        ],
    }
    renamed = {"lengths": "d.lengths_narrow", f"verify_tokens_b{rows}": "verify_tokens"}
    arg = lambda a: {**a, "buf": renamed.get(a["buf"], a["buf"])} if "buf" in a else a
    on = lambda set_: {"flag": "d.wide", "set": set_}
    return {
        **m,
        "buffers": {**m["buffers"], **buffers},
        "ops": {**m["ops"], **ops},
        "programs": {
            **m["programs"],
            "round": {
                **wide,
                "batch": {**wide["batch"], "groups": 1},
                "calls": head
                + [decide]
                + [{**c, "on": on(True)} for c in wide["calls"][ws:]]
                + [
                    {**c, "args": [arg(a) for a in c["args"]], "vars": {"tokens": {"mul": ["seqs", rows]}}, "on": on(False)}
                    for c in narrow["calls"][ns:]
                ],
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--kernels", type=Path, default=DEFAULT_KERNELS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--kv-scales", type=Path, default=DEFAULT_KV_SCALES)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-seqs", type=int, default=8)
    ap.add_argument("--context", type=int, default=1048640)
    ap.add_argument("--page-columns", type=int, default=16385)
    ap.add_argument("--dspark-k-scale", type=float, default=1.0)
    ap.add_argument("--dspark-v-scale", type=float, default=1.0)
    ap.add_argument("--sms", type=int, default=SMS)
    ap.add_argument("--shared-mem", type=int, default=SHARED_MEM)
    ap.add_argument(
        "--tc-bulk-keys", type=int, default=attn_manifest.TC_BULK_KEYS,
        help="SM103 prefill: bulk keys the dense tcgen05 scratch holds (multiple of 128); chunks beyond it "
        "fall back to the mma.sync bulk kernel",
    )
    ap.add_argument(
        "--teacher", type=int, default=0, metavar="K",
        help="teacher bundle for draft distillation: prefill emits every row's taps and full-vocab top-K",
    )
    ap.add_argument(
        "--block-size", type=int, default=dspark_manifest.DSPARK_BLOCK_SIZE,
        choices=dspark_manifest.DSPARK_BLOCK_SIZES,
        help="DSpark round rows per sequence (anchor + drafts); non-8 sizes need the `_b{n}` / `_q{n}` kernel builds",
    )
    ap.add_argument(
        "--narrow", type=int, choices=dspark_manifest.DSPARK_BLOCK_SIZES, metavar="N",
        help="also a round of N rows (program `round_bN`) next to the `--block-size` one, for a server that "
        "widens a sequence's rounds while they go well (kern-serve --rows N --widen <block-size>)",
    )
    ap.add_argument(
        "--branch", type=float, metavar="P",
        help="make the wide round decide in its graph, for one sequence: verify wide when the product of the "
        "narrow round's drafts' max q reaches P, else verify the narrow round's rows",
    )
    ap.add_argument(
        "--verify", choices=("rs", "match"), default="rs",
        help="round acceptance: rejection sampling (drafter samples from q, accept min(1, p/q), residual redraw) "
        "or exact match of greedy drafts against target samples",
    )
    args = ap.parse_args()

    kernels_dir = args.kernels if args.kernels.is_absolute() else ROOT / args.kernels
    out_dir = args.out if args.out.is_absolute() else ROOT / args.out
    kv_path = args.kv_scales if args.kv_scales.is_absolute() else ROOT / args.kv_scales

    kv_scales = _load_kv_scales(kv_path)
    if args.branch is not None and args.narrow is None:
        ap.error("--branch picks between the round and the --narrow one")
    if args.narrow is not None and args.narrow >= args.block_size:
        ap.error(f"--narrow {args.narrow}: the narrow round must be narrower than --block-size {args.block_size}")
    build = functools.partial(
        build_manifest,
        kernels_dir,
        kv_scales,
        max_seqs=args.max_seqs,
        chunk=args.chunk,
        context=args.context,
        page_columns=args.page_columns,
        dspark_k_scale=args.dspark_k_scale,
        dspark_v_scale=args.dspark_v_scale,
        sms=args.sms,
        shared_mem=args.shared_mem,
        tc_bulk_keys=args.tc_bulk_keys,
        teacher_k=args.teacher,
        rs_verify=args.verify == "rs",
        max_rows=args.block_size,
    )
    manifest = build(block_size=args.block_size)
    if args.narrow is not None:
        manifest = with_round(manifest, build(block_size=args.narrow), args.narrow)
        if args.branch is not None:
            manifest = with_branch(manifest, args.narrow, args.branch)
    write_bundle(manifest, kernels_dir, out_dir, args.checkpoint)
    if attn_manifest.TC_BULK:
        print(
            f"attn_full_prefill: tcgen05 bulk up to {args.tc_bulk_keys} keys (seq_len <= "
            f"{args.tc_bulk_keys + attn_manifest.REL_EXTENT + attn_manifest.PAGE - 1}); "
            + ("longer chunks use the mma.sync fallback" if attn_manifest.max_bulk_keys(args.context) > args.tc_bulk_keys
               else "covers --context")
        )
    print(
        f"Generated {out_dir / 'model.json'} "
        f"(modules={len(manifest['modules'])}, buffers={len(manifest['buffers'])}, "
        f"ops={len(manifest['ops'])}, programs={list(manifest['programs'].keys())})"
    )


if __name__ == "__main__":
    main()
