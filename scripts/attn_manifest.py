#!/usr/bin/env python3
"""M3 manifest builders & state contracts for Inkling-2-Mini (sconv, attn_prologue, rel_attention).

Exports:
  - Unified state constants (PAGE, RING, KV_BYTES_PER_TOKEN, SEQ_STATE_BYTES, offsets)
  - Typed builders: register_modules, register_states, register_buffers, register_ops,
    emit_load_calls (and alias emit_derive_calls), emit_sconv_kv, emit_sconv_attn,
    emit_sconv_mlp, emit_sconv_spec_commit, emit_layer_calls, emit_swa_spec_commit
  - Standalone helper: build_unit_manifest(...) for CPU kern verify & GPU unit tests
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from arch import SM103, SMS  # noqa: E402

# ---------------------------------------------------------------------------
# Unified Architectural State & Geometry Constants
# ---------------------------------------------------------------------------
PAGE = 64
RING = 1024
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
REL_DIM = 16
REL_EXTENT = 1024
HIDDEN_SIZE = 2304

KV_FULL_LAYERS = 9  # 8 target full visits + 1 MTP full layer (reserved for M4)
KV_HALF_PAGE_BYTES = KV_HEADS * PAGE * HEAD_DIM          # 65,536 B
KV_LAYER_PAGE_BYTES = 2 * KV_HALF_PAGE_BYTES            # 131,072 B
KV_PAGE_BYTES = KV_FULL_LAYERS * KV_LAYER_PAGE_BYTES    # 1,179,648 B
KV_BYTES_PER_TOKEN = KV_FULL_LAYERS * 2 * KV_HEADS * HEAD_DIM  # 18,432 B

SCONV_WIDTHS = {"k": 1024, "v": 1024, "attn": 2304, "mlp": 2304}
SCONV_STREAM_OFFSETS = {"k": 0, "v": 6144, "attn": 12288, "mlp": 26112}
SCONV_RAW_COL_OFFSETS = {"k": 0, "v": 1024, "attn": 2048, "mlp": 4352}
SCONV_RAW_ROW_ELEMS = 6656
SCONV_VISIT_BYTES = 3 * (1024 + 1024 + 2304 + 2304) * 2  # 39,936 B
SCONV_TOTAL_BYTES = 48 * SCONV_VISIT_BYTES              # 1,916,928 B

SWA_HALF_VISIT_BYTES = KV_HEADS * RING * HEAD_DIM       # 1,048,576 B
SWA_VISIT_BYTES = 2 * SWA_HALF_VISIT_BYTES              # 2,097,152 B
SWA_TARGET_OFFSET = SCONV_TOTAL_BYTES                   # 1,916,928 B
SWA_TARGET_TOTAL_BYTES = 40 * SWA_VISIT_BYTES           # 83,886,080 B
SWA_MTP_OFFSET = SWA_TARGET_OFFSET + SWA_TARGET_TOTAL_BYTES  # 85,803,008 B
SWA_MTP_TOTAL_BYTES = 2 * SWA_VISIT_BYTES               # 4,194,304 B
SEQ_STATE_TAIL_PAD_BYTES = 8064                         # 63 * 128 B tail alignment reserve (M3/M4 contract)
SEQ_STATE_BYTES = SWA_MTP_OFFSET + SWA_MTP_TOTAL_BYTES + SEQ_STATE_TAIL_PAD_BYTES  # 90,005,376 B
assert SEQ_STATE_BYTES == 90_005_376 and SEQ_STATE_BYTES % 128 == 0

NUM_PHYS_LAYERS = 24
NUM_VISITS = 48
FULL_LAYER_IDS = (5, 11, 17, 23)
FULL_VISIT_IDS = (5, 11, 17, 23, 29, 35, 41, 47)
VISIT_TO_PHYS = tuple(range(6)) + tuple(range(6, 18)) * 3 + tuple(range(18, 24))
VISIT_TO_FULL_IDX = {v: i for i, v in enumerate(FULL_VISIT_IDS)}
VISIT_TO_SWA_IDX = {
    v: idx
    for idx, v in enumerate(v for v in range(NUM_VISITS) if v not in VISIT_TO_FULL_IDX)
}

FULL_VERIFY_TABLE_SEQS = 8  # rel_verify_sm120 keeps the per-seq split table in 8-entry smem arrays up to here
FULL_VERIFY_SPLIT_BANDS = (  # above it: seqs lo..hi -> S * seqs splits
    (FULL_VERIFY_TABLE_SEQS + 1, 64, 7),
    (65, 128, 4),
    (129, None, 2),
)
FULL_VERIFY_CTAS_PER_SM = {8: 3, 10: 3, 12: 2, 16: 2}  # `full_split` occupancy per verify row count (168 / 255 regs)
FULL_VERIFY_MAX_SPLITS = 64  # combine_dyn reads at most two splits per lane


def full_verify_splits(sms: int, ctas_per_sm: int) -> int:
    """Total splits for seqs <= FULL_VERIFY_TABLE_SEQS: one full wave of split CTAs (x 8 kv heads)."""
    return min(sms * ctas_per_sm // 8, FULL_VERIFY_MAX_SPLITS)

# SM103 full-attention prefill bulk (tokens >= TC_BULK_MIN_TOKENS): gather paged FP8 KV into dense bf16 Kd / Vd,
# tcgen05 FMHA over TC_BULK_SPLITS key splits, combine. Kd / Vd hold tc_bulk_keys + TC_BULK_SPLITS * 128 rows;
# chunks with more bulk keys than that skip the three stages and run kern_rel_full_bulk_m128_s3_over_sm103.
TC_BULK = SM103
# Paired BF16 GEMM rows 2..16: GB300 384-thread tiles, SM120 the 256-thread originals.
PAIR_ARCH, PAIR_BLOCK = ("sm103", 384) if SM103 else ("sm120", 256)
TC_BULK_MODULES = ("bulk_attn_sm103", "rel_attn_full_sm103") if TC_BULK else ()
TC_VERIFY_FULL_Q16_SMEM = 95744
TC_BULK_SPLITS = 3
TC_BULK_KEYS = 131072
TC_BULK_MIN_TOKENS = 513

DEFAULT_CONTEXT = 1048576 + PAGE  # 1,048,640 (headroom for a DSpark round's rows)
DEFAULT_PAGE_COLUMNS = DEFAULT_CONTEXT // PAGE + 1  # 16,385


SPEC_BLOCK = 8  # default DSpark round rows per sequence (anchor + drafts)

# Target verify attention entries in rel_verify_sm120 per round block size. Hook for the verify-attention owner:
# block 10 reads the `_q10` builds (same params as the 8-row kernels).
# `full_split_o3` runs 3 CTAs per SM (seqs >= 2); for 12 / 16 rows it is a separate Q-in-smem build.
VERIFY_ATTN_ENTRIES: dict[int, dict[str, str]] = {
    8: {
        "full_split": "kern_attn_full_verify_split",
        "full_split_o3": "kern_attn_full_verify_split",
        "full_combine": "kern_attn_verify_combine_dyn",
        "swa_split": "kern_attn_swa_verify_split",
    },
    **{
        q: {
            "full_split": (
                "kern_attn_full_verify_split_q16_tcgen05"
                if TC_BULK and q == 16
                else f"kern_attn_full_verify_split_q{q}"
            ),
            "full_split_o3": (
                "kern_attn_full_verify_split_q16_tcgen05"
                if TC_BULK and q == 16
                else f"kern_attn_full_verify_split_q{q}" + ("_o3" if q >= 12 else "")
            ),
            "full_combine": f"kern_attn_verify_combine_dyn_q{q}",
            "swa_split": (
                "kern_attn_swa_verify_split_q16_2wg" if q == 16 else f"kern_attn_swa_verify_split_q{q}"
            ),
        }
        for q in (10, 12, 16)
    },
}


def spec_suffix(block_size: int) -> str:
    """Module suffix of sconv / attn_prologue builds for `block_size` round rows (-DDSPARK_BLOCK)."""
    if block_size not in VERIFY_ATTN_ENTRIES:
        raise ValueError(f"block size {block_size}: verify kernels exist for {tuple(VERIFY_ATTN_ENTRIES)}")
    return "" if block_size == SPEC_BLOCK else f"_b{block_size}"


def _b(name: str, offset: int = 0) -> dict[str, Any]:
    return {"buf": name, "offset": offset} if offset else {"buf": name}


def _s(name: str, offset: int = 0) -> dict[str, Any]:
    return {"state": name, "offset": offset} if offset else {"state": name}


def _i32(v: int) -> dict[str, int]:
    return {"i32": int(v)}


def _i64(v: int) -> dict[str, int]:
    return {"i64": int(v)}


def _f32(v: float) -> dict[str, float]:
    return {"f32": float(v)}


def _ceil_div(expr: str | int, d: int) -> dict[str, list[Any]]:
    return {"ceil_div": [expr, d]}


def _mul(a: Any, b: Any) -> dict[str, list[Any]]:
    return {"mul": [a, b]}


ATTN_DSL_MODULES = (
    "attn_log_tau",
    "attn_full_prefill_bulk",
    "attn_full_prefill_bulk64",
    "attn_full_prefill_tail",
    "attn_full_prefill_split",
    "attn_full_decode1",
    "attn_full_decode8",
    "attn_full_verify",
    "attn_swa_prefill",
    "attn_swa_decode1",
    "attn_swa_decode8",
    "attn_swa_verify",
    "attn_combine_s8",
    "attn_combine_s16",
    "attn_combine_s32",
    "attn_combine_s64",
)


def load_dsl(kernels_dir: Path) -> dict[str, Any]:
    """Resolve M3 Triton AOT module metadata from dsl.json / <mod>.json / attn_dsl.json matching live .cubin SHA-256."""
    dsl_modules: dict[str, Any] = {}
    dsl_path = kernels_dir / "dsl.json"
    if dsl_path.exists():
        dsl_modules.update(json.loads(dsl_path.read_text()).get("modules", {}))
    attn_dsl_path = kernels_dir / "attn_dsl.json"
    attn_modules: dict[str, Any] = {}
    if attn_dsl_path.exists():
        attn_modules = json.loads(attn_dsl_path.read_text()).get("modules", {})

    resolved: dict[str, Any] = {}
    for mod in ATTN_DSL_MODULES:
        cubin_path = kernels_dir / f"{mod}.cubin"
        if not cubin_path.exists():
            raise FileNotFoundError(f"Missing M3 Triton cubin: {cubin_path}")
        live_sha = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
        candidates: list[dict[str, Any]] = []
        if mod in dsl_modules:
            candidates.append(dsl_modules[mod])
        per_mod_path = kernels_dir / f"{mod}.json"
        if per_mod_path.exists():
            candidates.append(json.loads(per_mod_path.read_text()))
        if mod in attn_modules:
            candidates.append(attn_modules[mod])
        chosen = next((c for c in candidates if c.get("sha256") == live_sha), None)
        if chosen is None:
            raise RuntimeError(
                f"No DSL metadata matches live {cubin_path.name} sha256={live_sha} "
                f"(checked dsl.json, {mod}.json, attn_dsl.json)"
            )
        resolved[mod] = chosen
    return {"modules": resolved}


def register_modules(
    modules: dict[str, Any],
    kernels_dir: Path,
    dsl: dict[str, Any] | None = None,
    block_size: int = SPEC_BLOCK,
) -> dict[str, Any]:
    """Register sconv.cubin, attn_prologue.cubin (+ their round builds for `block_size`), and all attn_*.cubin
    Triton AOT modules."""
    if dsl is None:
        dsl = load_dsl(kernels_dir)
    suf = spec_suffix(block_size)
    spec_builds = (f"sconv{suf}", f"attn_prologue{suf}") if suf else ()
    tc_verify = ("rel_verify_tcgen05_sm103",) if (TC_BULK and block_size == 16) else ()
    for mod_name in ("sconv", "attn_prologue", "rel_attn_sm120", "rel_verify_sm120", "bf16_gemv_sm120", *TC_BULK_MODULES, *tc_verify, *spec_builds):
        cubin_path = kernels_dir / f"{mod_name}.cubin"
        modules[mod_name] = {
            "source": cubin_path.name,
            "sha256": hashlib.sha256(cubin_path.read_bytes()).hexdigest(),
        }
    for mod_name, info in dsl["modules"].items():
        modules[mod_name] = {
            "source": info["source"],
            "sha256": info["sha256"],
        }
    return dsl


def register_states(states: dict[str, Any]) -> None:
    states["kv"] = {"bytes_per_token": KV_BYTES_PER_TOKEN}
    states["seq_state"] = {"bytes_per_seq": SEQ_STATE_BYTES}


def register_buffers(
    buffers: dict[str, Any],
    max_seqs: int = 8,
    chunk: int = 2048,
    context: int = DEFAULT_CONTEXT,
    page_columns: int = DEFAULT_PAGE_COLUMNS,
    include_inputs: bool = True,
    include_scales: bool = True,
    block_size: int = SPEC_BLOCK,
) -> None:
    """Declare shared M3 input, workspace, and carry scale buffers."""
    round_rows = max_seqs * block_size
    if include_inputs:
        buffers.setdefault(
            "positions",
            {"dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "position", "domain": {"min": 0, "max": context - 1}},
        )
        buffers.setdefault(
            "valid",
            {"dtype": "i32", "shape": ["tokens"], "kind": "input", "fill": "valid", "domain": {"min": 0, "max": 1}},
        )
        buffers.setdefault(
            "lengths",
            {"dtype": "i32", "shape": ["seqs"], "kind": "input", "fill": "seq_len", "domain": {"min": 1, "max": context}},
        )
        buffers.setdefault(
            "pages",
            {"dtype": "i32", "shape": ["seqs", page_columns], "kind": "input", "domain": {"index_into": "kv", "stride": PAGE}},
        )
        buffers.setdefault(
            "seq_state.lines",
            {"dtype": "i32", "shape": [1, "seqs"], "kind": "input", "domain": {"index_into": "seq_state", "stride": SEQ_STATE_BYTES}},
        )

    part_tokens = max(64, round_rows)
    buffers["sconv.dyn_k"] = {"dtype": "bf16", "shape": ["tokens", 32], "kind": "workspace"}
    buffers["sconv.dyn_v"] = {"dtype": "bf16", "shape": ["tokens", 32], "kind": "workspace"}
    buffers["sconv.k_out"] = {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "workspace"}
    buffers["sconv.v_out"] = {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "workspace"}
    buffers["sconv.verify_raw"] = {
        "dtype": "bf16",
        "shape": [NUM_VISITS, round_rows, SCONV_RAW_ROW_ELEMS],
        "kind": "workspace",
    }

    buffers["attn.tau"] = {"dtype": "f32", "shape": ["tokens"], "kind": "workspace"}
    buffers["attn.q_clip"] = {"dtype": "bf16", "shape": ["tokens", HEADS, HEAD_DIM], "kind": "workspace"}
    buffers["attn.rel_bias"] = {"dtype": "bf16", "shape": ["tokens", HEADS, REL_EXTENT], "kind": "workspace"}
    buffers["attn.swa_k"] = {"dtype": "fp8e4m3", "shape": ["tokens", KV_HEADS, HEAD_DIM], "kind": "workspace"}
    buffers["attn.swa_v"] = {"dtype": "fp8e4m3", "shape": ["tokens", KV_HEADS, HEAD_DIM], "kind": "workspace"}
    buffers["attn.verify_swa_k"] = {
        "dtype": "fp8e4m3",
        "shape": [40, round_rows, KV_HEADS, HEAD_DIM],
        "kind": "workspace",
    }
    buffers["attn.verify_swa_v"] = {
        "dtype": "fp8e4m3",
        "shape": [40, round_rows, KV_HEADS, HEAD_DIM],
        "kind": "workspace",
    }
    buffers["attn.o_part"] = {"dtype": "f32", "shape": [64, part_tokens, HEADS, HEAD_DIM], "kind": "workspace"}
    buffers["attn.lse_part"] = {"dtype": "f32", "shape": [64, part_tokens, HEADS], "kind": "workspace"}
    buffers["attn.out"] = {"dtype": "bf16", "shape": ["tokens", HEADS * HEAD_DIM], "kind": "workspace"}

    if include_scales:
        for v in range(NUM_VISITS):
            buffers[f"attn.v{v}.k_scale"] = {"dtype": "f32", "shape": [1], "kind": "carry"}
            buffers[f"attn.v{v}.v_scale"] = {"dtype": "f32", "shape": [1], "kind": "carry"}


def _triton_launch(
    dsl: dict[str, Any],
    mod_name: str,
    params: list[str],
    grid: list[Any],
    args: list[Any],
    *,
    pdl: bool = False,
    when: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info = dsl["modules"][mod_name]
    launch: dict[str, Any] = {
        "module": mod_name,
        "entry": info["entry"],
        "params": [*params, *info["abi_tail"]],
        "grid": grid,
        "block": info["block"],
        "args": [*args, _i64(0), _i64(0)],
    }
    if info["shared_mem"]:
        launch["shared_mem"] = info["shared_mem"]
    if pdl:
        launch["pdl"] = True
    if when is not None:
        launch["when"] = when
    return launch


def max_bulk_keys(context: int) -> int:
    """Most bulk keys a prefill chunk can attend to with seq_len <= context (bulk_contract.cuh bulk_keys)."""
    return max(context - REL_EXTENT, 0) // PAGE * PAGE


def tc_bulk_prefill(max_tokens: int, max_keys: int, fallback: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """attn_full_prefill bulk launches (gather, tcgen05 FMHA, combine[, over-capacity m128]) and their scratch."""
    if max_keys <= 0 or max_keys % 128:
        raise ValueError(f"tc_bulk_keys must be a positive multiple of 128, got {max_keys}")
    s = TC_BULK_SPLITS
    rows = max_keys + s * 128
    when = {"var": "tokens", "min": TC_BULK_MIN_TOKENS}
    bf16_bytes = 2

    def tensormap(base: dict[str, Any], dims: list[int], strides: list[int], box: list[int]) -> dict[str, Any]:
        return {**base, "dtype": "bf16", "dims": dims, "strides": strides, "box": box, "swizzle": 128, "l2_promotion": 128}

    def kv_map(scratch: str) -> dict[str, Any]:
        return tensormap(
            {"scratch": scratch}, [HEAD_DIM, rows, KV_HEADS],
            [KV_HEADS * HEAD_DIM * bf16_bytes, HEAD_DIM * bf16_bytes], [64, 128, 1],
        )

    q_map = tensormap(
        {"param": 0}, [HEAD_DIM, max_tokens, HEADS // KV_HEADS, KV_HEADS],
        [HEADS * HEAD_DIM * bf16_bytes, HEAD_DIM * bf16_bytes, HEADS // KV_HEADS * HEAD_DIM * bf16_bytes], [64, 128, 1, 1],
    )
    launches = [
        {
            "module": "bulk_attn_sm103",
            "entry": f"kern_bulk_gather_s{s}",
            "params": ["in state", "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "i32", "i32"],
            "grid": [TC_BULK_KEYS // PAGE, 2, 1],
            "block": [512, 1, 1],
            "args": [{"param": 1}, {"param": 5}, {"param": 6}, {"scratch": "kd"}, {"scratch": "vd"}, {"param": 8},
                     _i32(max_keys)],
            "when": when,
        },
        {
            "module": "bulk_attn_sm103",
            "entry": "bulk_fmha_sm103",
            "params": ["bytes<512>"],
            "grid": [_ceil_div("tokens", 256), HEADS, s],
            "block": [512, 1, 1],
            "shared_mem": 164048,
            "args": [{"pack": {"size": 512, "fields": [
                {"at": 0, "tensormap": q_map},
                {"at": 128, "tensormap": kv_map("kd")},
                {"at": 256, "tensormap": kv_map("vd")},
                {"at": 384, "param": 6},
                {"at": 392, "scratch": "o_split"},
                {"at": 400, "scratch": "lse_split"},
                {"at": 408, "var": "tokens"},
                {"at": 412, "i32": s},
                {"at": 416, "param": 11},
                {"at": 420, "i32": max_keys},
            ]}}],
            "when": when,
        },
        {
            "module": "bulk_attn_sm103",
            "entry": f"kern_bulk_combine_s{s}",
            "params": ["in buffer<f32>", "in buffer<f32>", "in buffer<i32>", "out buffer<f32>", "out buffer<f32>", "i32", "i32"],
            "grid": [_mul("tokens", HEADS * 32 // 256), 1, 1],
            "block": [256, 1, 1],
            "args": [{"scratch": "o_split"}, {"scratch": "lse_split"}, {"param": 6}, {"scratch": "o_bulk"},
                     {"scratch": "lse_bulk"}, {"param": 8}, _i32(max_keys)],
            "when": when,
        },
    ]
    over = {
        "module": "rel_attn_full_sm103",
        "entry": "kern_rel_full_bulk_m128_s3_over_sm103",
        "params": ["in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "out buffer<f32>",
                   "i32", "i32", "f32"],
        "grid": [_ceil_div("tokens", 128), HEADS, 1],
        "block": [256, 1, 1],
        "shared_mem": 81920,
        "args": [{"param": 0}, {"param": 1}, {"param": 5}, {"param": 6}, {"scratch": "o_bulk"}, {"scratch": "lse_bulk"},
                 {"param": 8}, _i32(max_keys), {"param": 11}],
        "when": when,
    }
    scratch = {
        "kd": {"dtype": "bf16", "shape": [rows, KV_HEADS, HEAD_DIM]},
        "vd": {"dtype": "bf16", "shape": [rows, KV_HEADS, HEAD_DIM]},
        "o_split": {"dtype": "f32", "shape": [s, "tokens", HEADS, HEAD_DIM]},
        "lse_split": {"dtype": "f32", "shape": [s, "tokens", HEADS]},
    }
    return [*launches, *([over] if fallback else [])], scratch


def register_ops(
    ops: dict[str, Any],
    dsl: dict[str, Any],
    max_seqs: int = 8,
    page_columns: int = DEFAULT_PAGE_COLUMNS,
    *,
    max_tokens: int | None = None,
    context: int = DEFAULT_CONTEXT,
    tc_bulk_keys: int = TC_BULK_KEYS,
    block_size: int = SPEC_BLOCK,
    sms: int = SMS,
) -> None:
    """Register all M3 sconv, attn_prologue, SWA commit, and rel_attention ops; round (verify / spec commit)
    launches use the `block_size` builds."""
    suf = spec_suffix(block_size)
    verify_entries = VERIFY_ATTN_ENTRIES[block_size]
    # Linear projection for dynamic sconv weight_proj & general bf16 gemm
    # Small-M (tokens <= 32) uses SM120 256-bit v8.b32 direct-register MMA/GEMV with PDL;
    # tokens >= 33 falls back to cuBLASLt BF16 TN.
    ops.setdefault(
        "m3_gemm_bf16",
        {
            "params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i32"],
            "impl": {
                "launches": [
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemv_m1_sm120",
                        "grid": [1088, 1, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "max": 1},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_m8_sm120",
                        "grid": [1088, 1, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 2, "max": 8},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_m16_sm120",
                        "grid": [1088, 1, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 9, "max": 16},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_m32_sm120",
                        "grid": [1088, 1, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 17, "max": 32},
                    },
                    {
                        "entry": "extern:cublaslt_bf16_tn",
                        "when": {"var": "tokens", "min": 33},
                    },
                ]
            },
        },
    )
    # Wave-matched GB300 1-wave BF16 attention projections for round/decode (M<=16); SM120 keeps m3_gemm_bf16.
    def _replace_launches(base_launches: list[dict[str, Any]], overrides: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**l, **overrides[l["entry"]]} if l.get("entry") in overrides else l for l in base_launches]

    ops.setdefault(
        "m3_gemm_bf16_wide",
        {
            "params": ops["m3_gemm_bf16"]["params"],
            "impl": {
                "launches": _replace_launches(
                    ops["m3_gemm_bf16"]["impl"]["launches"],
                    {"kern_bf16_gemm_m16_sm120": {"entry": "kern_bf16_gemm_m16w_sm120"}},
                )
            },
        },
    )
    ops.setdefault(
        "m3_gemm_bf16_qrgskv",
        {
            "params": ops["m3_gemm_bf16"]["params"],
            "impl": {
                "launches": _replace_launches(
                    ops["m3_gemm_bf16"]["impl"]["launches"],
                    {
                        "kern_bf16_gemm_m8_sm120": {
                            "entry": "kern_bf16_qrgskv_m8_sm103",
                            "grid": [538, 1, 1],
                            "block": [192, 1, 1],
                        },
                        "kern_bf16_gemm_m16_sm120": {
                            "entry": "kern_bf16_qrgskv_m16_sm103",
                            "grid": [538, 1, 1],
                            "block": [192, 1, 1],
                        },
                    } if SM103 else {},
                )
            },
        },
    )
    ops.setdefault(
        "m3_gemm_bf16_qrgs",
        {
            "params": ops["m3_gemm_bf16"]["params"],
            "impl": {
                "launches": _replace_launches(
                    ops["m3_gemm_bf16"]["impl"]["launches"],
                    {
                        "kern_bf16_gemm_m8_sm120": {
                            "entry": "kern_bf16_qrgs_m8_sm103",
                            "grid": [410, 1, 1],
                            "block": [288, 1, 1],
                        },
                        "kern_bf16_gemm_m16_sm120": {
                            "entry": "kern_bf16_qrgs_m16_sm103",
                            "grid": [410, 1, 1],
                            "block": [288, 1, 1],
                        },
                    } if SM103 else {},
                )
            },
        },
    )
    ops.setdefault(
        "m3_gemm_bf16_oproj",
        {
            "params": ops["m3_gemm_bf16"]["params"],
            "impl": {
                "launches": _replace_launches(
                    ops["m3_gemm_bf16"]["impl"]["launches"],
                    {
                        "kern_bf16_gemm_m8_sm120": {
                            "entry": "kern_bf16_oproj_m8_sm103",
                            "grid": [288, 1, 1],
                            "block": [512, 1, 1],
                        },
                        "kern_bf16_gemm_m16_sm120": {
                            "entry": "kern_bf16_oproj_m16_sm103",
                            "grid": [288, 1, 1],
                            "block": [512, 1, 1],
                        },
                    } if SM103 else {},
                )
            },
        },
    )
    gemm_params = ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i32"]
    pair_params = [
        "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
        "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
        "i32", "i32", "i32",
    ]
    pair_cublas_0 = [
        {"param": 0}, {"param": 1}, {"param": 2},
        {"param": 6}, {"param": 7}, {"param": 8},
    ]
    pair_cublas_1 = [
        {"param": 3}, {"param": 4}, {"param": 5},
        {"param": 6}, {"param": 7}, {"param": 8},
    ]
    # Dual-stream paired BF16 GEMM (e.g. k_proj + v_proj with distinct inputs x_k != x_v).
    ops.setdefault(
        "m3_gemm_bf16_pair",
        {
            "params": pair_params,
            "impl": {
                "launches": [
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m1_sm120",
                        "grid": [128, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "max": 1},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": f"kern_bf16_gemm_pair_m8_{PAIR_ARCH}",
                        "grid": [128, 2, 1],
                        "block": [PAIR_BLOCK, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 2, "max": 8},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": f"kern_bf16_gemm_pair_m16_{PAIR_ARCH}",
                        "grid": [128, 2, 1],
                        "block": [PAIR_BLOCK, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 9, "max": 16},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m32_sm120",
                        "grid": [128, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 17, "max": 32},
                    },
                    {
                        "entry": "extern:cublaslt_bf16_tn",
                        "params": gemm_params,
                        "args": pair_cublas_0,
                        "when": {"var": "tokens", "min": 33},
                    },
                    {
                        "entry": "extern:cublaslt_bf16_tn",
                        "params": gemm_params,
                        "args": pair_cublas_1,
                        "when": {"var": "tokens", "min": 33},
                    },
                ]
            },
        },
    )
    # Dual-stream small-N paired BF16 GEMM (N=32 dynamic sconv weight_proj; beats cuBLASLt through M=64).
    ops.setdefault(
        "m3_gemm_bf16_pair_dyn",
        {
            "params": pair_params,
            "impl": {
                "launches": [
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m1_sm120",
                        "grid": [32, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "max": 1},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m8_sm120",
                        "grid": [4, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 2, "max": 8},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m16_sm120",
                        "grid": [4, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 9, "max": 16},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m32_sm120",
                        "grid": [4, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 17, "max": 32},
                    },
                    {
                        "module": "bf16_gemv_sm120",
                        "entry": "kern_bf16_gemm_pair_m64_sm120",
                        "grid": [4, 2, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "when": {"var": "tokens", "min": 33, "max": 64},
                    },
                    {
                        "entry": "extern:cublaslt_bf16_tn",
                        "params": gemm_params,
                        "args": pair_cublas_0,
                        "when": {"var": "tokens", "min": 65},
                    },
                    {
                        "entry": "extern:cublaslt_bf16_tn",
                        "params": gemm_params,
                        "args": pair_cublas_1,
                        "when": {"var": "tokens", "min": 65},
                    },
                ]
            },
        },
    )
    ops["m3_fill_f32"] = {
        "params": ["out buffer<f32>", "i32", "f32"],
        "impl": {
            "launches": [
                {
                    "module": "attn_prologue",
                    "entry": "kern_fill_f32",
                    "grid": [1, 1, 1],
                    "block": [1, 1, 1],
                }
            ]
        },
    }
    ops["m3_gate_sink"] = {
        "params": [
            "in buffer<f32>", "in buffer<bf16>", "in buffer<f32>", "in buffer<bf16>",
            "out buffer<bf16>", "i32", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": "attn_prologue",
                    "entry": "kern_gate_sink_bf16",
                    "grid": ["tokens", 1, 1],
                    "block": [768, 1, 1],
                }
            ]
        },
    }

    # ---------------- sconv ops ----------------
    for c_width in (1024, 2304):
        grid_y = (c_width + 1023) // 1024
        ops[f"sconv_static_{c_width}_prefill"] = {
            "params": [
                "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
                "out buffer<bf16>", "i32", "i32", "i64",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "sconv",
                        "entry": "kern_sconv_static_prefill",
                        "params": [
                            "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
                            "out buffer<bf16>", "i32", "i32", "i32", "i64",
                        ],
                        "grid": ["tokens", grid_y, 1],
                        "block": [128, 1, 1],
                        "args": [
                            {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                            {"param": 5}, _i32(c_width), {"param": 6}, {"param": 7}, {"param": 8},
                        ],
                    }
                ]
            },
        }
        ops[f"sconv_static_{c_width}_decode"] = {
            "params": [
                "in buffer<bf16>", "in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>",
                "in buffer<i32>", "out buffer<bf16>", "i32", "i64",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "sconv",
                        "entry": "kern_sconv_static_decode",
                        "params": [
                            "in buffer<bf16>", "in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>",
                            "in buffer<i32>", "out buffer<bf16>", "i32", "i32", "i64",
                        ],
                        "grid": ["seqs", grid_y, 1],
                        "block": [128, 1, 1],
                        "pdl": True,
                        "args": [
                            {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                            {"param": 5}, {"param": 6}, _i32(c_width), {"param": 7}, {"param": 8},
                        ],
                    }
                ]
            },
        }
        ops[f"sconv_static_{c_width}_verify"] = {
            "params": [
                "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
                "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "i32", "i64", "i64", "i32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": f"sconv{suf}",
                        "entry": "kern_sconv_static_verify",
                        "params": [
                            "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
                            "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i64", "i64", "i32",
                        ],
                        "grid": ["tokens", grid_y, 1],
                        "block": [128, 1, 1],
                        "pdl": True,
                        "args": [
                            {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                            {"param": 5}, {"param": 6}, {"param": 7}, _i32(c_width),
                            {"param": 8}, {"param": 9}, {"param": 10}, {"param": 11},
                        ],
                    }
                ]
            },
        }
        ops[f"sconv_prefill_commit_{c_width}"] = {
            "params": ["in buffer<bf16>", "inout state", "in buffer<i32>", "i32", "i32", "i64"],
            "impl": {
                "launches": [
                    {
                        "module": "sconv",
                        "entry": "kern_sconv_prefill_commit",
                        "params": ["in buffer<bf16>", "inout state", "in buffer<i32>", "i32", "i32", "i32", "i64"],
                        "grid": [grid_y, 1, 1],
                        "block": [128, 1, 1],
                        "args": [{"param": 0}, {"param": 1}, {"param": 2}, _i32(c_width), {"param": 3}, {"param": 4}, {"param": 5}],
                    }
                ]
            },
        }

    # MLP static sconv with fused addend + optional residual
    ops["sconv_mlp_prefill"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
            "out buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "i32", "i32", "i64", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": "sconv",
                    "entry": "kern_sconv_static_mlp_prefill",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
                        "out buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "i32", "i32", "i32", "i64", "i32",
                    ],
                    "grid": ["tokens", 3, 1],
                    "block": [128, 1, 1],
                    "args": [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"param": 7}, _i32(2304),
                        {"param": 8}, {"param": 9}, {"param": 10}, {"param": 11},
                    ],
                }
            ]
        },
    }
    ops["sconv_mlp_decode"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>",
            "in buffer<i32>", "out buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "i32", "i64", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": "sconv",
                    "entry": "kern_sconv_static_mlp_decode",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>",
                        "in buffer<i32>", "out buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "i32", "i32", "i64", "i32",
                    ],
                    "grid": ["seqs", 3, 1],
                    "block": [128, 1, 1],
                    "pdl": True,
                    "args": [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"param": 7}, {"param": 8}, _i32(2304),
                        {"param": 9}, {"param": 10}, {"param": 11},
                    ],
                }
            ]
        },
    }
    ops["sconv_mlp_verify"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
            "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "i32", "i64", "i64", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"sconv{suf}",
                    "entry": "kern_sconv_static_mlp_verify",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
                        "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
                        "i32", "i32", "i64", "i64", "i32", "i32",
                    ],
                    "grid": ["tokens", 3, 1],
                    "block": [128, 1, 1],
                    "pdl": True,
                    "args": [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 9},
                        _i32(2304), {"param": 10}, {"param": 11}, {"param": 12}, {"param": 13}, {"param": 14},
                    ],
                }
            ]
        },
    }

    # Dynamic sconv (C=1024)
    ops["sconv_dynamic_prefill"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
            "out buffer<bf16>", "i32", "i32", "i64",
        ],
        "impl": {
            "launches": [
                {
                    "module": "sconv",
                    "entry": "kern_sconv_dynamic_prefill",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>",
                        "in buffer<i64>", "out buffer<bf16>", "i32", "i32", "i64",
                    ],
                    "grid": ["tokens", 1, 1],
                    "block": [128, 1, 1],
                }
            ]
        },
    }
    ops["sconv_dynamic_decode"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "inout state", "in buffer<i32>",
            "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>", "i32", "i64",
        ],
        "impl": {
            "launches": [
                {
                    "module": "sconv",
                    "entry": "kern_sconv_dynamic_decode",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "inout state", "in buffer<i32>",
                        "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>", "i32", "i64",
                    ],
                    "grid": ["seqs", 1, 1],
                    "block": [128, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["sconv_dynamic_verify"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>",
            "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "i32", "i64", "i64", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"sconv{suf}",
                    "entry": "kern_sconv_dynamic_verify",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>",
                        "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>",
                        "i32", "i64", "i64", "i32",
                    ],
                    "grid": ["tokens", 1, 1],
                    "block": [128, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["moe_combine_sconv_mlp_verify"] = {
        "params": [
            "in buffer<bf16>", "in buffer<i32>", "in buffer<bf16>", "in state", "in buffer<i32>",
            "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "i64", "i64", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"sconv{suf}",
                    "entry": "kern_moe_combine_sconv_mlp_verify",
                    "params": [
                        "in buffer<bf16>", "in buffer<i32>", "in buffer<bf16>", "in state", "in buffer<i32>",
                        "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>",
                        "in buffer<bf16>", "in buffer<bf16>", "i64", "i64", "i32", "i32",
                    ],
                    "grid": ["seqs", 36, 1],
                    "block": [block_size * 8, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["sconv_static_1024_pair_verify"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
            "in state", "in buffer<i32>", "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>",
            "i32", "i32", "i64", "i64", "i64", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"sconv{suf}",
                    "entry": "kern_sconv_static_1024_pair_verify",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
                        "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
                        "in state", "in buffer<i32>", "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>",
                        "i32", "i32", "i64", "i64", "i64", "i32", "i32",
                    ],
                    "grid": ["tokens", 2, 1],
                    "block": [128, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["sconv_dynamic_pair_verify"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
            "in state", "in buffer<i32>", "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>",
            "i32", "i32", "i64", "i64", "i64", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"sconv{suf}",
                    "entry": "kern_sconv_dynamic_pair_verify",
                    "params": [
                        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
                        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
                        "in state", "in buffer<i32>", "in buffer<i64>", "in buffer<i32>", "out buffer<bf16>",
                        "i32", "i32", "i64", "i64", "i64", "i32", "i32",
                    ],
                    "grid": ["tokens", 2, 1],
                    "block": [128, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["sconv_spec_commit_all"] = {
        "params": ["in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i32>", "in buffer<i32>"],
        "impl": {
            "launches": [
                {
                    "module": f"sconv{suf}",
                    "entry": "kern_sconv_spec_commit_all",
                    "params": ["in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "i32"],
                    "grid": ["seqs", NUM_VISITS, 3],
                    "block": [128, 1, 1],
                    "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, _i32(max_seqs)],
                }
            ]
        },
    }

    # ---------------- attn_prologue + SWA commit ops ----------------
    ops["attn_log_tau"] = {
        "params": ["in buffer<i64>", "out buffer<f32>", "i32"],
        "impl": {
            "launches": [
                _triton_launch(
                    dsl,
                    "attn_log_tau",
                    ["in buffer<i64>", "out buffer<f32>", "i32"],
                    [_ceil_div("tokens", 256), 1, 1],
                    [{"param": 0}, {"param": 1}, {"param": 2}],
                )
            ]
        },
    }
    ops["attn_log_tau_decode"] = {
        "params": ["in buffer<i64>", "out buffer<f32>", "i32"],
        "impl": {
            "launches": [
                _triton_launch(
                    dsl,
                    "attn_log_tau",
                    ["in buffer<i64>", "out buffer<f32>", "i32"],
                    [_ceil_div("seqs", 256), 1, 1],
                    [{"param": 0}, {"param": 1}, {"param": 2}],
                )
            ]
        },
    }
    ops["attn_prologue_full_prefill"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>",
            "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<i32>",
            "inout state", "out buffer<bf16>", "out buffer<bf16>",
            "i32", "i32", "i32", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": "attn_prologue",
                    "entry": "kern_attn_prologue_full_prefill",
                    "grid": ["tokens", 6, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    for op_name, grid_x in (
        ("attn_prologue_full_decode", "seqs"),
        ("attn_prologue_full_verify", "tokens"),
    ):
        ops[op_name] = {
            "params": [
                "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
                "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>",
                "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<i32>", "in buffer<i32>",
                "inout state", "out buffer<bf16>", "out buffer<bf16>",
                "i32", "i32", "i32", "i32", "i32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "attn_prologue",
                        "entry": "kern_attn_prologue_full_decode",
                        "params": [
                            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
                            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>",
                            "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<i32>", "in buffer<i32>",
                            "inout state", "out buffer<bf16>", "out buffer<bf16>",
                            "i32", "i32", "i32", "i32", "i32", "i32",
                        ],
                        "grid": [grid_x, 6, 1],
                        "block": [256, 1, 1],
                        "pdl": True,
                        "args": [
                            *[{"param": j} for j in range(21)],
                            _i32(page_columns),
                        ],
                    }
                ]
            },
        }
    ops["attn_prologue_swa_prefill"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<f32>", "in buffer<f32>",
            "out buffer<bf16>", "out buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<fp8e4m3>",
            "i32", "i32", "i32", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": "attn_prologue",
                    "entry": "kern_attn_prologue_swa_prefill",
                    "grid": ["tokens", 6, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["attn_prologue_swa_decode"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<f32>", "in buffer<f32>",
            "in buffer<i64>", "in buffer<i32>", "in buffer<i32>", "inout state",
            "out buffer<bf16>", "out buffer<bf16>",
            "i32", "i32", "i32", "i32", "i64",
        ],
        "impl": {
            "launches": [
                {
                    "module": "attn_prologue",
                    "entry": "kern_attn_prologue_swa_decode",
                    "grid": ["seqs", 6, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["attn_prologue_swa_verify"] = {
        "params": [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<f32>", "in buffer<f32>",
            "in buffer<i32>", "in buffer<i32>",
            "out buffer<bf16>", "out buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<fp8e4m3>",
            "i32", "i32", "i32", "i32",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"attn_prologue{suf}",
                    "entry": "kern_attn_prologue_swa_verify",
                    "grid": ["tokens", 6, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["swa_ring_commit_prefill"] = {
        "params": [
            "in buffer<fp8e4m3>", "in buffer<fp8e4m3>", "in buffer<i64>", "in buffer<i32>",
            "inout state", "i32", "i64",
        ],
        "impl": {
            "launches": [
                {
                    "module": "attn_prologue",
                    "entry": "kern_swa_ring_commit_prefill",
                    "grid": ["tokens", 8, 1],
                    "block": [32, 1, 1],
                    "pdl": True,
                }
            ]
        },
    }
    ops["spec_swa_commit"] = {
        "params": [
            "in buffer<fp8e4m3>", "in buffer<fp8e4m3>", "in buffer<i64>", "in buffer<i32>",
            "in buffer<i32>", "in buffer<i32>", "inout state",
        ],
        "impl": {
            "launches": [
                {
                    "module": f"attn_prologue{suf}",
                    "entry": "kern_spec_swa_commit_all",
                    "params": [
                        "in buffer<fp8e4m3>", "in buffer<fp8e4m3>", "in buffer<i64>", "in buffer<i32>",
                        "in buffer<i32>", "in buffer<i32>", "inout state", "i32",
                    ],
                    "grid": ["seqs", 40, 1],
                    "block": [256, 1, 1],
                    "args": [*[{"param": j} for j in range(7)], _i32(max_seqs)],
                }
            ]
        },
    }

    # ---------------- rel_attention ops ----------------
    full_if_params = [
        "in buffer<bf16>", "in state", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>",
        "i32", "i32", "i32", "f32", "f32",
    ]
    full_k_params_gated = [
        "in buffer<bf16>", "in state", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "out buffer<f32>",
        "i32", "i32", "i32", "i32", "f32", "f32",
    ]
    full_k_params_part = [
        "in buffer<bf16>", "in state", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "out buffer<f32>",
        "i32", "i32", "i32", "i32", "f32", "f32",
    ]
    combine_params = [
        "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>",
        "i32", "i32", "i32",
    ]

    # Full Prefill: split-KV (tokens <= 64) or 2-phase bulk + tail (tokens >= 65)
    full_bulk_params = [
        "in buffer<bf16>", "in state",
        "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "out buffer<f32>",
        "i32", "i32", "f32",
    ]
    full_tail_params = [
        "in buffer<bf16>", "in state", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "in buffer<f32>", "in buffer<f32>", "out buffer<bf16>",
        "i32", "i32", "i32", "i32", "f32", "f32",
    ]
    sm120_bulk = {
        "module": "rel_attn_sm120",
        "entry": "kern_rel_full_prefill_bulk_bf16_m128_sm120",
        "params": full_bulk_params,
        "grid": [_ceil_div("tokens", 128), HEADS, 1],
        "block": [256, 1, 1],
        "shared_mem": 49152,
        "args": [
            {"param": 0}, {"param": 1},
            {"param": 5}, {"param": 6}, {"scratch": "o_bulk"}, {"scratch": "lse_bulk"},
            {"param": 8}, _i32(page_columns), {"param": 11},
        ],
        "when": {"var": "tokens", "min": TC_BULK_MIN_TOKENS},
    }
    bulk_launches, bulk_scratch = (
        tc_bulk_prefill(
            max_tokens or max(2048, max_seqs * block_size), tc_bulk_keys, max_bulk_keys(context) > tc_bulk_keys,
        ) if TC_BULK else ([sm120_bulk], {})
    )
    ops["attn_full_prefill"] = {
        "params": full_if_params,
        "impl": {
            "scratch": {
                "o_part": {"dtype": "f32", "shape": [16, 64, HEADS, HEAD_DIM]},
                "lse_part": {"dtype": "f32", "shape": [16, 64, HEADS]},
                "o_bulk": {"dtype": "f32", "shape": ["tokens", HEADS, HEAD_DIM]},
                "lse_bulk": {"dtype": "f32", "shape": ["tokens", HEADS]},
                **bulk_scratch,
            },
            "launches": [
                _triton_launch(
                    dsl,
                    "attn_full_prefill_split",
                    full_k_params_part,
                    [_ceil_div("tokens", 8), 8 * 16, 1],
                    [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 8}, _i32(page_columns), {"param": 9}, {"param": 10},
                        {"param": 11}, {"param": 12},
                    ],
                    when={"var": "tokens", "max": 64},
                ),
                _triton_launch(
                    dsl,
                    "attn_combine_s16",
                    combine_params,
                    ["tokens", HEADS, 4],
                    [
                        {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 3}, {"param": 4}, {"param": 7},
                        {"param": 8}, {"param": 9}, {"param": 10},
                    ],
                    pdl=True,
                    when={"var": "tokens", "max": 64},
                ),
                {
                    "module": "rel_attn_sm120",
                    "entry": "kern_rel_full_prefill_bulk_bf16_m64_sm120",
                    "params": full_bulk_params,
                    "grid": [_ceil_div("tokens", 64), HEADS, 1],
                    "block": [128, 1, 1],
                    "shared_mem": 49152,
                    "args": [
                        {"param": 0}, {"param": 1},
                        {"param": 5}, {"param": 6}, {"scratch": "o_bulk"}, {"scratch": "lse_bulk"},
                        {"param": 8}, _i32(page_columns), {"param": 11},
                    ],
                    "when": {"var": "tokens", "min": 65, "max": 512},
                },
                *bulk_launches,
                _triton_launch(
                    dsl,
                    "attn_full_prefill_tail",
                    full_tail_params,
                    [_ceil_div("tokens", 32), HEADS, 1],
                    [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"scratch": "o_bulk"}, {"scratch": "lse_bulk"},
                        {"param": 7},
                        {"param": 8}, _i32(page_columns), {"param": 9}, {"param": 10},
                        {"param": 11}, {"param": 12},
                    ],
                    pdl=True,
                    when={"var": "tokens", "min": 65},
                ),
            ],
        },
    }

    # Full Decode: 64 splits when seqs <= 1, 32 splits when seqs >= 2
    ops["attn_full_decode"] = {
        "params": full_if_params,
        "impl": {
            "scratch": {
                "o_part": {"dtype": "f32", "shape": [64, "seqs", HEADS, HEAD_DIM]},
                "lse_part": {"dtype": "f32", "shape": [64, "seqs", HEADS]},
            },
            "launches": [
                _triton_launch(
                    dsl,
                    "attn_full_decode1",
                    full_k_params_part,
                    [1, 8 * 64, 1],
                    [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 8}, _i32(page_columns), {"param": 9}, {"param": 10},
                        {"param": 11}, {"param": 12},
                    ],
                    when={"var": "seqs", "max": 1},
                ),
                _triton_launch(
                    dsl,
                    "attn_combine_s64",
                    combine_params,
                    ["seqs", HEADS, 4],
                    [
                        {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 3}, {"param": 4}, {"param": 7},
                        {"param": 8}, {"param": 9}, {"param": 10},
                    ],
                    pdl=True,
                    when={"var": "seqs", "max": 1},
                ),
                _triton_launch(
                    dsl,
                    "attn_full_decode8",
                    full_k_params_part,
                    [1, 8 * 32, "seqs"],
                    [
                        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4},
                        {"param": 5}, {"param": 6}, {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 8}, _i32(page_columns), {"param": 9}, {"param": 10},
                        {"param": 11}, {"param": 12},
                    ],
                    when={"var": "seqs", "min": 2},
                ),
                _triton_launch(
                    dsl,
                    "attn_combine_s32",
                    combine_params,
                    ["seqs", HEADS, 4],
                    [
                        {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 3}, {"param": 4}, {"param": 7},
                        {"param": 8}, {"param": 9}, {"param": 10},
                    ],
                    pdl=True,
                    when={"var": "seqs", "min": 2},
                ),
            ],
        },
    }

    # Full Verify: SM120 CUDA 2-phase bulk+tail proportional dynamic split-KV + 4-warp float4 PDL combine.
    # Up to FULL_VERIFY_TABLE_SEQS seqs: one wave of split CTAs, balanced across sequences by KV pages.
    # Above: S splits per seq by FULL_VERIFY_SPLIT_BANDS (total_splits is a var expression, packed).
    use_tcgen05_full = TC_BULK and block_size == 16
    single_splits = full_verify_splits(sms, FULL_VERIFY_CTAS_PER_SM[block_size])
    table_splits = single_splits if use_tcgen05_full else full_verify_splits(sms, 3)
    full_verify_split_params = [
        "in buffer<bf16>", "in state", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>",
        "out buffer<f32>", "out buffer<f32>",
        "i32", "i32", "f32", "f32", "i32",
    ]
    full_verify_comb_dyn_params = [
        "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "out buffer<bf16>",
        "i32", "i32", "i32", "i32",
    ]

    def full_verify_pair(entry: str, grid_x: Any, total: dict[str, Any], split_tail: str, when_cond: dict[str, Any]):
        split = {
            "module": "rel_verify_tcgen05_sm103" if use_tcgen05_full else "rel_verify_sm120",
            "entry": entry,
            "params": [*full_verify_split_params[:-1], split_tail],
            "grid": [grid_x, 8, 1],
            "block": [256, 1, 1] if use_tcgen05_full else [128, 1, 1],
            **({"shared_mem": TC_VERIFY_FULL_Q16_SMEM} if use_tcgen05_full else {}),
            "pdl": True,
            "args": [
                {"param": 0}, {"param": 1}, {"param": 2},
                {"param": 5}, {"param": 6},
                {"scratch": "o_part"}, {"scratch": "lse_part"},
                {"param": 8}, _i32(page_columns), {"param": 11}, {"param": 12},
                total,
            ],
            "when": when_cond,
        }
        combine = {
            "module": "rel_verify_sm120",
            "entry": verify_entries["full_combine"],
            "params": [*full_verify_comb_dyn_params[:-1], split_tail],
            "grid": ["tokens", HEADS, 1],
            "block": [32, 1, 1],
            "args": [
                {"scratch": "o_part"}, {"scratch": "lse_part"},
                {"param": 3}, {"param": 4}, {"param": 6}, {"param": 7},
                {"param": 8}, {"param": 9}, {"param": 10}, total,
            ],
            "pdl": True,
            "when": when_cond,
        }
        return [split, combine]

    many = max_seqs > FULL_VERIFY_TABLE_SEQS
    fixed_bands = (
        (verify_entries["full_split"], single_splits, {"var": "seqs", "max": 1}),
        (verify_entries["full_split_o3"], table_splits,
         {"var": "seqs", "min": 2, "max": FULL_VERIFY_TABLE_SEQS if many else max_seqs}),
    )
    many_bands = [(lo, hi, s) for lo, hi, s in FULL_VERIFY_SPLIT_BANDS if lo <= max_seqs]
    full_verify_launches = [
        *(l for e, total, when_cond in fixed_bands for l in full_verify_pair(e, total, _i32(total), "i32", when_cond)),
        *(
            l
            for lo, hi, s in many_bands
            for l in full_verify_pair(
                verify_entries["full_split_o3"],
                _mul("seqs", s),
                {"pack": {"size": 4, "fields": [{"at": 0, "expr": _mul("seqs", s)}]}},
                "bytes<4>",
                {"var": "seqs", "min": lo, **({"max": hi} if hi is not None and hi < max_seqs else {})},
            )
        ),
    ]
    ops["attn_full_verify"] = {
        "params": full_if_params,
        "impl": {
            "scratch": {
                "o_part": {"dtype": "f32", "shape": [max(single_splits, table_splits, 41), "tokens", HEADS, HEAD_DIM]},
                "lse_part": {"dtype": "f32", "shape": [max(single_splits, table_splits, 41), "tokens", HEADS]},
            },
            "launches": full_verify_launches,
        },
    }

    # SWA ops (cur: prefill & verify; ring-only: decode1 & decode8)
    swa_cur_if_params = [
        "in buffer<bf16>", "in state", "in buffer<fp8e4m3>", "in buffer<fp8e4m3>",
        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>",
        "i32", "i32", "i32", "f32", "f32",
    ]
    swa_cur_k_params_gated = [
        "in buffer<bf16>", "in state", "in buffer<fp8e4m3>", "in buffer<fp8e4m3>",
        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "out buffer<f32>",
        "i32", "i32", "i32", "f32", "f32",
    ]
    swa_ring_if_params = [
        "in buffer<bf16>", "in state",
        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>",
        "i32", "i32", "i32", "f32", "f32",
    ]
    swa_ring_k_params_gated = [
        "in buffer<bf16>", "in state",
        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "out buffer<f32>",
        "i32", "i32", "i32", "f32", "f32",
    ]
    swa_ring_k_params_part = [
        "in buffer<bf16>", "in state",
        "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<f32>", "out buffer<f32>",
        "i32", "i32", "i32", "f32", "f32",
    ]

    ops["attn_swa_prefill"] = {
        "params": swa_cur_if_params,
        "impl": {
            "launches": [
                {
                    "module": "rel_attn_sm120",
                    "entry": "kern_rel_swa_prefill_m64_sm120",
                    "grid": [_ceil_div("tokens", 64), HEADS, 1],
                    "block": [128, 1, 1],
                    "shared_mem": 41984,
                    "when": {"var": "tokens", "max": 512},
                },
                {
                    "module": "rel_attn_sm120",
                    "entry": "kern_rel_swa_prefill_m128_sm120",
                    "grid": [_ceil_div("tokens", 128), HEADS, 1],
                    "block": [256, 1, 1],
                    "shared_mem": 69632,
                    "when": {"var": "tokens", "min": 513},
                },
            ],
        },
    }

    # SWA Verify: SM120 CUDA split-KV + 1-warp float4 combine (dedicated cur split, adaptive by seqs)
    swa_verify_split_params = [
        "in buffer<bf16>", "in state", "in buffer<fp8e4m3>", "in buffer<fp8e4m3>",
        "in buffer<bf16>", "in buffer<i32>", "in buffer<i32>",
        "out buffer<f32>", "out buffer<f32>",
        "i32", "f32", "f32", "i32", "i32",
    ]
    swa_verify_launches: list[dict[str, Any]] = []
    swa_split_block = 256 if block_size == 16 else 128
    swa_bands = (
        (9, 8, {"var": "seqs", "max": 2}),
        (5, 4, {"var": "seqs", "min": 3}),
    )
    swa_max_splits = max(ns for ns, _, _ in swa_bands)
    for num_splits, ring_splits, when_cond in swa_bands:
        swa_verify_launches.append(
            {
                "module": "rel_verify_sm120",
                "entry": verify_entries["swa_split"],
                "params": swa_verify_split_params,
                "grid": [num_splits, 8, "seqs"],
                "block": [swa_split_block, 1, 1],
                "pdl": True,
                "args": [
                    {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3},
                    {"param": 4}, {"param": 7}, {"param": 8},
                    {"scratch": "o_part"}, {"scratch": "lse_part"},
                    {"param": 10}, {"param": 13}, {"param": 14},
                    _i32(num_splits), _i32(ring_splits),
                ],
                "when": when_cond,
            }
        )
        swa_verify_launches.append(
            {
                "module": "rel_verify_sm120",
                "entry": f"kern_attn_verify_combine_s{num_splits}",
                "params": combine_params,
                "grid": ["tokens", HEADS, 1],
                "block": [32, 1, 1],
                "args": [
                    {"scratch": "o_part"}, {"scratch": "lse_part"},
                    {"param": 5}, {"param": 6}, {"param": 9},
                    {"param": 10}, {"param": 11}, {"param": 12},
                ],
                "pdl": True,
                "when": when_cond,
            }
        )
    ops["attn_swa_verify"] = {
        "params": swa_cur_if_params,
        "impl": {
            "scratch": {
                "o_part": {"dtype": "f32", "shape": [swa_max_splits, "tokens", HEADS, HEAD_DIM]},
                "lse_part": {"dtype": "f32", "shape": [swa_max_splits, "tokens", HEADS]},
            },
            "launches": swa_verify_launches,
        },
    }

    # SWA Decode: 8 splits when seqs <= 1, single-split gated when seqs >= 2
    ops["attn_swa_decode"] = {
        "params": swa_ring_if_params,
        "impl": {
            "scratch": {
                "o_part": {"dtype": "f32", "shape": [8, "seqs", HEADS, HEAD_DIM]},
                "lse_part": {"dtype": "f32", "shape": [8, "seqs", HEADS]},
                "dummy_lse": {"dtype": "f32", "shape": [1]},
            },
            "launches": [
                _triton_launch(
                    dsl,
                    "attn_swa_decode1",
                    swa_ring_k_params_part,
                    [1, 8 * 8, 1],
                    [
                        *[{"param": j} for j in range(7)],
                        {"scratch": "o_part"}, {"scratch": "lse_part"},
                        *[{"param": j} for j in range(8, 13)],
                    ],
                    when={"var": "seqs", "max": 1},
                ),
                _triton_launch(
                    dsl,
                    "attn_combine_s8",
                    combine_params,
                    ["seqs", HEADS, 4],
                    [
                        {"scratch": "o_part"}, {"scratch": "lse_part"},
                        {"param": 3}, {"param": 4}, {"param": 7},
                        {"param": 8}, {"param": 9}, {"param": 10},
                    ],
                    pdl=True,
                    when={"var": "seqs", "max": 1},
                ),
                _triton_launch(
                    dsl,
                    "attn_swa_decode8",
                    swa_ring_k_params_gated,
                    [1, 8, "seqs"],
                    [
                        *[{"param": j} for j in range(8)],
                        {"scratch": "dummy_lse"},
                        *[{"param": j} for j in range(8, 13)],
                    ],
                    when={"var": "seqs", "min": 2},
                ),
            ],
        },
    }


def emit_load_calls(
    load_calls: list[dict[str, Any]],
    kv_scales: dict[str, dict[str, float]] | None,
    ops: dict[str, Any],
    buffers: dict[str, Any],
) -> dict[int, tuple[float, float]]:
    """Populate `load` (`once: true`) calls for all 48 visits' k_scale / v_scale carry buffers.

    Returns {visit_idx: (k_scale, v_scale)} for baking sm_scale and v_scale into rel_attention calls.
    """
    ops.setdefault(
        "m3_fill_f32",
        {
            "params": ["out buffer<f32>", "i32", "f32"],
            "impl": {
                "launches": [
                    {
                        "module": "attn_prologue",
                        "entry": "kern_fill_f32",
                        "grid": [1, 1, 1],
                        "block": [1, 1, 1],
                    }
                ]
            },
        },
    )
    scales: dict[int, tuple[float, float]] = {}
    for v in range(NUM_VISITS):
        entry = (kv_scales or {}).get(str(v), {"k": 1.0, "v": 1.0})
        ks = float(entry["k"])
        vs = float(entry["v"])
        scales[v] = (ks, vs)
        for suffix, val in (("k_scale", ks), ("v_scale", vs)):
            buf_name = f"attn.v{v}.{suffix}"
            if buf_name in buffers:
                load_calls.append(
                    {"label": buf_name, "op": "m3_fill_f32", "args": [_b(buf_name), _i32(1), _f32(val)]}
                )
    return scales


# Alias per PROJECT.md § Interface Contracts
emit_derive_calls = emit_load_calls


def _mode_tokens(mode: str) -> Any:
    if mode in ("prefill", "round"):
        return "tokens"
    if mode in ("decode", "decode_batch"):
        return "seqs"
    raise ValueError(f"Unsupported mode: {mode}")


def emit_sconv_kv(
    calls: list[dict[str, Any]],
    mode: str,
    visit_idx: int,
    phys_idx: int,
    k_in: dict[str, Any],
    v_in: dict[str, Any],
    x_k: dict[str, Any],
    x_v: dict[str, Any],
    k_out: dict[str, Any],
    v_out: dict[str, Any],
    *,
    stride_k: int = 1024,
    stride_v: int = 1024,
    max_seqs: int = 8,
    block_size: int = SPEC_BLOCK,
    positions_buf: str = "positions",
    valid_buf: str = "valid",
    lines_buf: str = "seq_state.lines",
) -> None:
    """Emit k_sconv and v_sconv calls for visit `visit_idx` (physical `phys_idx`)."""
    is_local = phys_idx not in FULL_LAYER_IDS
    t_var = _mode_tokens(mode)
    raw_base = visit_idx * max_seqs * block_size * SCONV_RAW_ROW_ELEMS

    use_pair_dyn = (not is_local) and (mode != "prefill")
    if use_pair_dyn:
        calls.append({
            "label": f"v{visit_idx}.kv_sconv.dyn",
            "op": "m3_gemm_bf16_pair_dyn",
            "args": [
                x_k, _b(f"model.llm.layers.{phys_idx}.attn.k_sconv.weight_proj"), _b("sconv.dyn_k"),
                x_v, _b(f"model.llm.layers.{phys_idx}.attn.v_sconv.weight_proj"), _b("sconv.dyn_v"),
                {"var": t_var}, _i32(32), _i32(HIDDEN_SIZE),
            ],
        })

    if mode == "round":
        stream_off_k = visit_idx * SCONV_VISIT_BYTES + SCONV_STREAM_OFFSETS["k"]
        stream_off_v = visit_idx * SCONV_VISIT_BYTES + SCONV_STREAM_OFFSETS["v"]
        raw_col_k = SCONV_RAW_COL_OFFSETS["k"]
        raw_col_v = SCONV_RAW_COL_OFFSETS["v"]
        if is_local:
            calls.append({
                "label": f"v{visit_idx}.kv_sconv.verify",
                "op": "sconv_static_1024_pair_verify",
                "args": [
                    k_in, _b(f"model.llm.layers.{phys_idx}.attn.k_sconv.weight"), k_out,
                    v_in, _b(f"model.llm.layers.{phys_idx}.attn.v_sconv.weight"), v_out,
                    _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), _b("sconv.verify_raw"),
                    _i32(stride_k), _i32(stride_v), _i64(stream_off_k), _i64(stream_off_v),
                    _i64(raw_base), _i32(raw_col_k), _i32(raw_col_v),
                ],
            })
        else:
            calls.append({
                "label": f"v{visit_idx}.kv_sconv.verify",
                "op": "sconv_dynamic_pair_verify",
                "args": [
                    k_in, _b(f"model.llm.layers.{phys_idx}.attn.k_sconv.static_w"), _b("sconv.dyn_k"), k_out,
                    v_in, _b(f"model.llm.layers.{phys_idx}.attn.v_sconv.static_w"), _b("sconv.dyn_v"), v_out,
                    _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), _b("sconv.verify_raw"),
                    _i32(stride_k), _i32(stride_v), _i64(stream_off_k), _i64(stream_off_v),
                    _i64(raw_base), _i32(raw_col_k), _i32(raw_col_v),
                ],
            })
        return

    for stream, x_in, x_src, out_buf, stride in (
        ("k", k_in, x_k, k_out, stride_k),
        ("v", v_in, x_v, v_out, stride_v),
    ):
        stream_off = visit_idx * SCONV_VISIT_BYTES + SCONV_STREAM_OFFSETS[stream]
        raw_col_off = SCONV_RAW_COL_OFFSETS[stream]
        if is_local:
            w_buf = _b(f"model.llm.layers.{phys_idx}.attn.{stream}_sconv.weight")
            if mode == "prefill":
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv",
                    "op": "sconv_static_1024_prefill",
                    "args": [x_in, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), out_buf, _i32(stride), {"var": "tokens"}, _i64(stream_off)],
                })
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv.commit",
                    "op": "sconv_prefill_commit_1024",
                    "args": [x_in, _s("seq_state"), _b(lines_buf), _i32(stride), {"var": "tokens"}, _i64(stream_off)],
                })
            elif mode in ("decode", "decode_batch"):
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv",
                    "op": "sconv_static_1024_decode",
                    "args": [x_in, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), out_buf, _i32(stride), _i64(stream_off)],
                })
            elif mode == "round":
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv.verify",
                    "op": "sconv_static_1024_verify",
                    "args": [x_in, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), out_buf, _b("sconv.verify_raw"), _i32(stride), _i64(stream_off), _i64(raw_base), _i32(raw_col_off)],
                })
        else:
            dyn_buf = _b(f"sconv.dyn_{stream}")
            w_static = _b(f"model.llm.layers.{phys_idx}.attn.{stream}_sconv.static_w")
            if not use_pair_dyn:
                w_proj = _b(f"model.llm.layers.{phys_idx}.attn.{stream}_sconv.weight_proj")
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv.dyn",
                    "op": "m3_gemm_bf16",
                    "args": [x_src, w_proj, dyn_buf, {"var": t_var}, _i32(32), _i32(HIDDEN_SIZE)],
                })
            if mode == "prefill":
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv",
                    "op": "sconv_dynamic_prefill",
                    "args": [x_in, w_static, dyn_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), out_buf, _i32(stride), {"var": "tokens"}, _i64(stream_off)],
                })
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv.commit",
                    "op": "sconv_prefill_commit_1024",
                    "args": [x_in, _s("seq_state"), _b(lines_buf), _i32(stride), {"var": "tokens"}, _i64(stream_off)],
                })
            elif mode in ("decode", "decode_batch"):
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv",
                    "op": "sconv_dynamic_decode",
                    "args": [x_in, w_static, dyn_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), out_buf, _i32(stride), _i64(stream_off)],
                })
            elif mode == "round":
                calls.append({
                    "label": f"v{visit_idx}.{stream}_sconv.verify",
                    "op": "sconv_dynamic_verify",
                    "args": [x_in, w_static, dyn_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), out_buf, _b("sconv.verify_raw"), _i32(stride), _i64(stream_off), _i64(raw_base), _i32(raw_col_off)],
                })


def emit_sconv_attn(
    calls: list[dict[str, Any]],
    mode: str,
    visit_idx: int,
    phys_idx: int,
    attn_proj_out: dict[str, Any],
    attn_out: dict[str, Any],
    *,
    stride_x: int = 2304,
    max_seqs: int = 8,
    block_size: int = SPEC_BLOCK,
    positions_buf: str = "positions",
    valid_buf: str = "valid",
    lines_buf: str = "seq_state.lines",
) -> None:
    """Emit attn_sconv call for visit `visit_idx` (physical `phys_idx`)."""
    w_buf = _b(f"model.llm.layers.{phys_idx}.attn_sconv.weight")
    stream_off = visit_idx * SCONV_VISIT_BYTES + SCONV_STREAM_OFFSETS["attn"]
    if mode == "prefill":
        calls.append({
            "label": f"v{visit_idx}.attn_sconv",
            "op": "sconv_static_2304_prefill",
            "args": [attn_proj_out, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), attn_out, _i32(stride_x), {"var": "tokens"}, _i64(stream_off)],
        })
        calls.append({
            "label": f"v{visit_idx}.attn_sconv.commit",
            "op": "sconv_prefill_commit_2304",
            "args": [attn_proj_out, _s("seq_state"), _b(lines_buf), _i32(stride_x), {"var": "tokens"}, _i64(stream_off)],
        })
    elif mode in ("decode", "decode_batch"):
        calls.append({
            "label": f"v{visit_idx}.attn_sconv",
            "op": "sconv_static_2304_decode",
            "args": [attn_proj_out, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), attn_out, _i32(stride_x), _i64(stream_off)],
        })
    elif mode == "round":
        raw_base = visit_idx * max_seqs * block_size * SCONV_RAW_ROW_ELEMS
        calls.append({
            "label": f"v{visit_idx}.attn_sconv.verify",
            "op": "sconv_static_2304_verify",
            "args": [attn_proj_out, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), attn_out, _b("sconv.verify_raw"), _i32(stride_x), _i64(stream_off), _i64(raw_base), _i32(SCONV_RAW_COL_OFFSETS["attn"])],
        })


def emit_sconv_mlp(
    calls: list[dict[str, Any]],
    mode: str,
    visit_idx: int,
    phys_idx: int,
    moe_out: dict[str, Any],
    out: dict[str, Any],
    addend: dict[str, Any],
    residual: dict[str, Any] | None,
    *,
    stride_x: int = 2304,
    max_seqs: int = 8,
    block_size: int = SPEC_BLOCK,
    positions_buf: str = "positions",
    valid_buf: str = "valid",
    lines_buf: str = "seq_state.lines",
    fused_moe: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> None:
    """Emit mlp_sconv with fused (residual + addend) + y epilogue."""
    w_buf = _b(f"model.llm.layers.{phys_idx}.mlp_sconv.weight")
    stream_off = visit_idx * SCONV_VISIT_BYTES + SCONV_STREAM_OFFSETS["mlp"]
    has_res = 1 if (residual is not None and (visit_idx % 6 != 0)) else 0
    res_arg = residual if has_res else addend

    if mode == "prefill":
        calls.append({
            "label": f"v{visit_idx}.mlp_sconv",
            "op": "sconv_mlp_prefill",
            "args": [moe_out, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), out, res_arg, addend, _i32(stride_x), {"var": "tokens"}, _i64(stream_off), _i32(has_res)],
        })
        calls.append({
            "label": f"v{visit_idx}.mlp_sconv.commit",
            "op": "sconv_prefill_commit_2304",
            "args": [moe_out, _s("seq_state"), _b(lines_buf), _i32(stride_x), {"var": "tokens"}, _i64(stream_off)],
        })
    elif mode in ("decode", "decode_batch"):
        calls.append({
            "label": f"v{visit_idx}.mlp_sconv",
            "op": "sconv_mlp_decode",
            "args": [moe_out, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), out, res_arg, addend, _i32(stride_x), _i64(stream_off), _i32(has_res)],
        })
    elif mode == "round":
        raw_base = visit_idx * max_seqs * block_size * SCONV_RAW_ROW_ELEMS
        if fused_moe is not None:
            down_bf16, src2dst = fused_moe
            calls.append({
                "label": f"v{visit_idx}.mlp_sconv.verify",
                "op": "moe_combine_sconv_mlp_verify",
                "args": [
                    down_bf16, src2dst, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf),
                    out, _b("sconv.verify_raw"), res_arg, addend,
                    _i64(stream_off), _i64(raw_base), _i32(SCONV_RAW_COL_OFFSETS["mlp"]), _i32(has_res),
                ],
            })
        else:
            calls.append({
                "label": f"v{visit_idx}.mlp_sconv.verify",
                "op": "sconv_mlp_verify",
                "args": [moe_out, w_buf, _s("seq_state"), _b(lines_buf), _b(positions_buf), _b(valid_buf), out, _b("sconv.verify_raw"), res_arg, addend, _i32(stride_x), _i64(stream_off), _i64(raw_base), _i32(SCONV_RAW_COL_OFFSETS["mlp"]), _i32(has_res)],
            })


def emit_sconv_spec_commit(
    calls: list[dict[str, Any]],
    accepted_buf: str = "spec.accepted",
    valid_buf: str = "valid",
    lines_buf: str = "seq_state.lines",
) -> None:
    calls.append({
        "label": "sconv.spec_commit_all",
        "op": "sconv_spec_commit_all",
        "args": [_b("sconv.verify_raw"), _s("seq_state"), _b(lines_buf), _b(accepted_buf), _b(valid_buf)],
    })


def emit_swa_spec_commit(
    calls: list[dict[str, Any]],
    accepted_buf: str = "spec.accepted",
    positions_buf: str = "positions",
    valid_buf: str = "valid",
    lines_buf: str = "seq_state.lines",
) -> None:
    calls.append({
        "label": "swa.spec_commit_all",
        "op": "spec_swa_commit",
        "args": [
            _b("attn.verify_swa_k"),
            _b("attn.verify_swa_v"),
            _b(positions_buf),
            _b(lines_buf),
            _b(accepted_buf),
            _b(valid_buf),
            _s("seq_state"),
        ],
    })


def emit_layer_calls(
    calls: list[dict[str, Any]],
    mode: str,
    visit_idx: int,
    phys_idx: int,
    q_buf: dict[str, Any],
    r_buf: dict[str, Any],
    k_buf: dict[str, Any],
    v_buf: dict[str, Any],
    gate_buf: dict[str, Any],
    sink_buf: dict[str, Any],
    out_buf: dict[str, Any],
    k_scale: float,
    v_scale: float,
    *,
    stride_q: int = 3072,
    stride_r: int = 384,
    stride_k: int = 1024,
    stride_v: int = 1024,
    stride_gate: int = 3072,
    stride_sink: int = 24,
    max_seqs: int = 8,
    block_size: int = SPEC_BLOCK,
    positions_buf: str = "positions",
    valid_buf: str = "valid",
    lengths_buf: str = "lengths",
    pages_buf: str = "pages",
    lines_buf: str = "seq_state.lines",
) -> None:
    """Emit attn_prologue + rel_attention (+ SWA prefill ring commit) for one visit."""
    is_local = phys_idx not in FULL_LAYER_IDS
    t_var = _mode_tokens(mode)
    q_scale_w = _b(f"model.llm.layers.{phys_idx}.attn.q_l2_clip.scale")
    r_scale_w = _b(f"model.llm.layers.{phys_idx}.attn.rel_l2_clip.scale")
    rel_proj_w = _b(f"model.llm.layers.{phys_idx}.attn.rel_logits_proj.proj")
    ks_carry = _b(f"attn.v{visit_idx}.k_scale")
    vs_carry = _b(f"attn.v{visit_idx}.v_scale")
    sm_scale = (HEAD_DIM**-0.5) * float(k_scale)

    if not is_local:
        full_idx = VISIT_TO_FULL_IDX[visit_idx]
        kv_state_arg = _s("kv", full_idx * KV_LAYER_PAGE_BYTES)
        if mode == "prefill":
            calls.append({
                "label": f"v{visit_idx}.attn_prologue",
                "op": "attn_prologue_full_prefill",
                "args": [
                    q_buf, r_buf, k_buf, v_buf, q_scale_w, r_scale_w, rel_proj_w,
                    _b("attn.tau"), ks_carry, vs_carry, _b(positions_buf), _b(pages_buf),
                    kv_state_arg, _b("attn.q_clip"), _b("attn.rel_bias"),
                    _i32(stride_q), _i32(stride_r), _i32(stride_k), _i32(stride_v), {"var": "tokens"},
                ],
            })
            attn_op = "attn_full_prefill"
        else:
            rows_per_seq = block_size if mode == "round" else 1
            prologue_op = "attn_prologue_full_verify" if mode == "round" else "attn_prologue_full_decode"
            calls.append({
                "label": f"v{visit_idx}.attn_prologue",
                "op": prologue_op,
                "args": [
                    q_buf, r_buf, k_buf, v_buf, q_scale_w, r_scale_w, rel_proj_w,
                    _b("attn.tau"), ks_carry, vs_carry, _b(positions_buf), _b(valid_buf), _b(pages_buf),
                    kv_state_arg, _b("attn.q_clip"), _b("attn.rel_bias"),
                    _i32(stride_q), _i32(stride_r), _i32(stride_k), _i32(stride_v), _i32(rows_per_seq),
                ],
            })
            if mode in ("decode", "decode_batch"):
                attn_op = "attn_full_decode"
            elif mode == "round":
                attn_op = "attn_full_verify"
            else:
                raise ValueError(f"Unsupported mode: {mode}")

        calls.append({
            "label": f"v{visit_idx}.rel_attention",
            "op": attn_op,
            "args": [
                _b("attn.q_clip"), kv_state_arg, _b("attn.rel_bias"), gate_buf, sink_buf,
                _b(pages_buf), _b(lengths_buf), out_buf,
                {"var": t_var}, _i32(stride_gate), _i32(stride_sink), _f32(sm_scale), _f32(v_scale),
            ],
        })
        return

    # Local SWA layer
    swa_idx = VISIT_TO_SWA_IDX[visit_idx]
    swa_off = SWA_TARGET_OFFSET + swa_idx * SWA_VISIT_BYTES
    swa_state_arg = _s("seq_state", swa_off)
    if mode == "prefill":
        calls.append({
            "label": f"v{visit_idx}.attn_prologue",
            "op": "attn_prologue_swa_prefill",
            "args": [
                q_buf, r_buf, k_buf, v_buf, q_scale_w, r_scale_w, rel_proj_w,
                ks_carry, vs_carry, _b("attn.q_clip"), _b("attn.rel_bias"),
                _b("attn.swa_k"), _b("attn.swa_v"),
                _i32(stride_q), _i32(stride_r), _i32(stride_k), _i32(stride_v), {"var": "tokens"},
            ],
        })
        calls.append({
            "label": f"v{visit_idx}.rel_attention",
            "op": "attn_swa_prefill",
            "args": [
                _b("attn.q_clip"), swa_state_arg, _b("attn.swa_k"), _b("attn.swa_v"),
                _b("attn.rel_bias"), gate_buf, sink_buf, _b(lines_buf), _b(lengths_buf), out_buf,
                {"var": "tokens"}, _i32(stride_gate), _i32(stride_sink), _f32(sm_scale), _f32(v_scale),
            ],
        })
        calls.append({
            "label": f"v{visit_idx}.swa_ring_commit",
            "op": "swa_ring_commit_prefill",
            "args": [
                _b("attn.swa_k"), _b("attn.swa_v"), _b(positions_buf), _b(lines_buf),
                _s("seq_state"), {"var": "tokens"}, _i64(swa_off),
            ],
        })
    elif mode in ("decode", "decode_batch"):
        calls.append({
            "label": f"v{visit_idx}.attn_prologue",
            "op": "attn_prologue_swa_decode",
            "args": [
                q_buf, r_buf, k_buf, v_buf, q_scale_w, r_scale_w, rel_proj_w,
                ks_carry, vs_carry, _b(positions_buf), _b(valid_buf), _b(lines_buf),
                _s("seq_state"), _b("attn.q_clip"), _b("attn.rel_bias"),
                _i32(stride_q), _i32(stride_r), _i32(stride_k), _i32(stride_v), _i64(swa_off),
            ],
        })
        attn_op = "attn_swa_decode"
        calls.append({
            "label": f"v{visit_idx}.rel_attention",
            "op": attn_op,
            "args": [
                _b("attn.q_clip"), swa_state_arg,
                _b("attn.rel_bias"), gate_buf, sink_buf, _b(lines_buf), _b(lengths_buf), out_buf,
                {"var": "seqs"}, _i32(stride_gate), _i32(stride_sink), _f32(sm_scale), _f32(v_scale),
            ],
        })
    elif mode == "round":
        slice_bytes = swa_idx * max_seqs * block_size * KV_HEADS * HEAD_DIM
        k_slice = _b("attn.verify_swa_k", slice_bytes)
        v_slice = _b("attn.verify_swa_v", slice_bytes)
        calls.append({
            "label": f"v{visit_idx}.attn_prologue",
            "op": "attn_prologue_swa_verify",
            "args": [
                q_buf, r_buf, k_buf, v_buf, q_scale_w, r_scale_w, rel_proj_w,
                ks_carry, vs_carry, _b(valid_buf), _b(lines_buf),
                _b("attn.q_clip"), _b("attn.rel_bias"), k_slice, v_slice,
                _i32(stride_q), _i32(stride_r), _i32(stride_k), _i32(stride_v),
            ],
        })
        calls.append({
            "label": f"v{visit_idx}.rel_attention",
            "op": "attn_swa_verify",
            "args": [
                _b("attn.q_clip"), swa_state_arg, k_slice, v_slice,
                _b("attn.rel_bias"), gate_buf, sink_buf, _b(lines_buf), _b(lengths_buf), out_buf,
                {"var": "tokens"}, _i32(stride_gate), _i32(stride_sink), _f32(sm_scale), _f32(v_scale),
            ],
        })


def prune_unused(manifest: dict[str, Any]) -> dict[str, Any]:
    """Prune unreferenced buffers/ops/modules/states/vars so `kern verify` passes on minimal test manifests."""
    used_ops: set[str] = set()
    used_bufs: set[str] = set()
    used_states: set[str] = set()
    used_vars: set[str] = set()

    def scan_expr(e: Any) -> None:
        if isinstance(e, str) and e in manifest["vars"]:
            used_vars.add(e)
        elif isinstance(e, dict):
            for v in e.values():
                scan_expr(v)
        elif isinstance(e, list):
            for v in e:
                scan_expr(v)

    for p in manifest["programs"].values():
        if "batch" in p and p["batch"]:
            scan_expr(p["batch"].get("rows"))
            scan_expr(p["batch"].get("context"))
        for c in p["calls"]:
            used_ops.add(c["op"])
            for a in c["args"]:
                if isinstance(a, dict):
                    if "buf" in a:
                        used_bufs.add(a["buf"])
                    if "state" in a:
                        used_states.add(a["state"])
                    if "var" in a:
                        used_vars.add(a["var"])
                    if "expr" in a:
                        scan_expr(a["expr"])

    manifest["ops"] = {k: v for k, v in manifest["ops"].items() if k in used_ops}
    used_mods: set[str] = set()
    for op in manifest["ops"].values():
        for l in op["impl"]["launches"]:
            if "module" in l:
                used_mods.add(l["module"])
            if "grid" in l:
                scan_expr(l["grid"])
            if "shared_mem" in l:
                scan_expr(l["shared_mem"])
            if "when" in l and l["when"]:
                used_vars.add(l["when"]["var"])
            for s in op["impl"].get("scratch", {}).values():
                scan_expr(s["shape"])
    manifest["modules"] = {k: v for k, v in manifest["modules"].items() if k in used_mods}
    manifest["buffers"] = {k: v for k, v in manifest["buffers"].items() if k in used_bufs}
    for b in manifest["buffers"].values():
        scan_expr(b["shape"])
        dom = b.get("domain")
        if dom:
            if "index_into" in dom and dom["index_into"] in manifest["states"]:
                used_states.add(dom["index_into"])
            scan_expr(dom.get("min"))
            scan_expr(dom.get("max"))
    manifest["states"] = {k: v for k, v in manifest["states"].items() if k in used_states}
    manifest["vars"] = {k: v for k, v in manifest["vars"].items() if k in used_vars}
    return manifest


def build_unit_manifest(
    kernels_dir: Path,
    *,
    max_seqs: int = 8,
    chunk: int = 2048,
    context: int = DEFAULT_CONTEXT,
    page_columns: int = DEFAULT_PAGE_COLUMNS,
    include_full_visit: int = 5,
    include_swa_visit: int = 0,
    kv_scales: dict[str, dict[str, float]] | None = None,
    block_size: int = SPEC_BLOCK,
) -> dict[str, Any]:
    """Build a standalone valid schema-v7 manifest exercising M3 ops for CPU `kern verify`."""
    modules: dict[str, Any] = {}
    states: dict[str, Any] = {}
    buffers: dict[str, Any] = {}
    ops: dict[str, Any] = {}
    dsl = register_modules(modules, kernels_dir, block_size=block_size)
    register_states(states)
    register_buffers(
        buffers, max_seqs=max_seqs, chunk=chunk, context=context, page_columns=page_columns, block_size=block_size,
    )
    register_ops(
        ops, dsl, max_seqs=max_seqs, page_columns=page_columns,
        max_tokens=max(chunk, max_seqs * block_size), context=context, block_size=block_size,
    )

    # Synthetic input/output/weight buffers to exercise all programs cleanly
    buffers["test.x_k"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "input"}
    buffers["test.x_v"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "input"}
    buffers["test.q"] = {"dtype": "bf16", "shape": ["tokens", 3072], "kind": "input"}
    buffers["test.r"] = {"dtype": "bf16", "shape": ["tokens", 384], "kind": "input"}
    buffers["test.k"] = {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "input"}
    buffers["test.v"] = {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "input"}
    buffers["test.gate"] = {"dtype": "bf16", "shape": ["tokens", 3072], "kind": "input"}
    buffers["test.sink"] = {"dtype": "bf16", "shape": ["tokens", 24], "kind": "input"}
    buffers["test.attn_proj"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "input"}
    buffers["test.moe_out"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "input"}
    buffers["test.res"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "input"}
    buffers["test.attn_sconv_out"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "workspace"}
    buffers["test.mlp_out"] = {"dtype": "bf16", "shape": ["tokens", HIDDEN_SIZE], "kind": "output"}
    buffers["test.attn_y"] = {"dtype": "bf16", "shape": ["tokens", 3072], "kind": "output"}
    buffers["spec.accepted"] = {"dtype": "i32", "shape": ["seqs"], "kind": "input", "domain": {"min": 1, "max": block_size}}

    for p in (VISIT_TO_PHYS[include_full_visit], VISIT_TO_PHYS[include_swa_visit]):
        buffers[f"model.llm.layers.{p}.attn.q_l2_clip.scale"] = {"dtype": "bf16", "shape": [24, 128], "kind": "input"}
        buffers[f"model.llm.layers.{p}.attn.rel_l2_clip.scale"] = {"dtype": "bf16", "shape": [24, 16], "kind": "input"}
        buffers[f"model.llm.layers.{p}.attn.rel_logits_proj.proj"] = {"dtype": "bf16", "shape": [16, 1024], "kind": "input"}
        buffers[f"model.llm.layers.{p}.attn_sconv.weight"] = {"dtype": "bf16", "shape": [2304, 4], "kind": "input"}
        buffers[f"model.llm.layers.{p}.mlp_sconv.weight"] = {"dtype": "bf16", "shape": [2304, 4], "kind": "input"}
        if p in FULL_LAYER_IDS:
            for st in ("k", "v"):
                buffers[f"model.llm.layers.{p}.attn.{st}_sconv.static_w"] = {"dtype": "bf16", "shape": [4, 1024], "kind": "input"}
                buffers[f"model.llm.layers.{p}.attn.{st}_sconv.weight_proj"] = {"dtype": "bf16", "shape": [32, HIDDEN_SIZE], "kind": "input"}
        else:
            for st in ("k", "v"):
                buffers[f"model.llm.layers.{p}.attn.{st}_sconv.weight"] = {"dtype": "bf16", "shape": [1024, 4], "kind": "input"}

    derive_calls: list[dict[str, Any]] = []
    unit_kv_scales = kv_scales if kv_scales is not None else {
        str(include_swa_visit): {"k": 0.0505, "v": 0.0252},
        str(include_full_visit): {"k": 0.0505, "v": 0.0252},
    }
    scales = emit_derive_calls(derive_calls, unit_kv_scales, ops, buffers)

    programs: dict[str, Any] = {
        "derive": {"derive": True, "calls": derive_calls},
    }
    for prog_name, mode, batch in (
        ("prefill", "prefill", {"groups": 1, "rows": "tokens", "context": "ctx"}),
        ("decode", "decode_batch", {"groups": max_seqs, "rows": 1}),
        ("round", "round", {"groups": max_seqs, "rows": block_size}),
    ):
        tau_op = "attn_log_tau_decode" if mode in ("decode", "decode_batch") else "attn_log_tau"
        tau_var = "seqs" if mode in ("decode", "decode_batch") else "tokens"
        calls: list[dict[str, Any]] = [
            {"label": "log_tau", "op": tau_op, "args": [_b("positions"), _b("attn.tau"), {"var": tau_var}]}
        ]
        for v_id in (include_swa_visit, include_full_visit):
            p_id = VISIT_TO_PHYS[v_id]
            ks_v, vs_v = scales[v_id]
            emit_sconv_kv(
                calls, mode, v_id, p_id,
                _b("test.k"), _b("test.v"), _b("test.x_k"), _b("test.x_v"),
                _b("sconv.k_out"), _b("sconv.v_out"), max_seqs=max_seqs, block_size=block_size,
            )
            emit_layer_calls(
                calls, mode, v_id, p_id,
                _b("test.q"), _b("test.r"), _b("sconv.k_out"), _b("sconv.v_out"),
                _b("test.gate"), _b("test.sink"), _b("test.attn_y"),
                ks_v, vs_v, max_seqs=max_seqs, block_size=block_size,
            )
            emit_sconv_attn(calls, mode, v_id, p_id, _b("test.attn_proj"), _b("test.attn_sconv_out"), max_seqs=max_seqs,
                            block_size=block_size)
            emit_sconv_mlp(
                calls, mode, v_id, p_id,
                _b("test.moe_out"), _b("test.mlp_out"), _b("test.attn_sconv_out"), _b("test.res"),
                max_seqs=max_seqs, block_size=block_size,
            )
        if mode == "round":
            emit_sconv_spec_commit(calls)
            emit_swa_spec_commit(calls)
        programs[prog_name] = {"batch": batch, "graph": mode != "prefill", "calls": calls}

    manifest = {
        "schema_version": 7,
        "model": "inkling-2-mini-m3-unit",
        "vars": {
            "tokens": {"max": max(chunk, max_seqs * block_size), "axis": "rows"},
            "seqs": {"max": max_seqs, "axis": "groups"},
            "ctx": {"max": context},
        },
        "states": states,
        "buffers": buffers,
        "modules": modules,
        "ops": ops,
        "programs": programs,
    }
    return prune_unused(manifest)
