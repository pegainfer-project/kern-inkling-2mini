# SPDX-License-Identifier: Apache-2.0
"""DSpark round block size: the `_b10` kernel builds (anchor + 9 drafts, 10 verify rows per sequence) against torch
references, with the 8-row builds run through the same references as a control.

Kernels are launched straight from the cubins in build/<arch> (scripts/arch.py) through the CUDA driver API (no kern runtime):
  KERN_RUN_GPU=1 python -m unittest tests/unit/test_dspark_block.py
CPU part (manifest wiring, no GPU):
  python -m unittest tests/unit/test_dspark_block.py
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from arch import BUILD_DIR, SHARED_MEM, SMS  # noqa: E402

import attn_manifest as am  # noqa: E402
import dspark_manifest as dm  # noqa: E402

RUN_GPU = os.environ.get("KERN_RUN_GPU") == "1"
BLOCKS = dm.DSPARK_BLOCK_SIZES
SEQ_STATE_BYTES = 90005376
SWA_TARGET_OFFSET = 1916928
SWA_VISIT_BYTES = 2097152
SCONV_VISIT_BYTES = 39936
RAW_ROW = 6656


# ---------------------------------------------------------------------------
# CUDA driver launcher
# ---------------------------------------------------------------------------


class Cubin:
    _cu = None

    def __init__(self, name: str):
        import torch

        torch.cuda.init()
        torch.zeros(1, device="cuda")
        if Cubin._cu is None:
            Cubin._cu = ctypes.CDLL("libcuda.so.1")
        self.cu = Cubin._cu
        self.mod = ctypes.c_void_p()
        self._check(self.cu.cuModuleLoad(ctypes.byref(self.mod), str(BUILD_DIR / f"{name}.cubin").encode()))
        self.funcs: dict[str, ctypes.c_void_p] = {}

    def _check(self, rc: int) -> None:
        if rc != 0:
            msg = ctypes.c_char_p()
            self.cu.cuGetErrorString(rc, ctypes.byref(msg))
            raise RuntimeError(f"CUDA driver error {rc}: {msg.value}")

    def launch(self, entry: str, grid, block, args, shared: int = 0) -> None:
        import torch

        if entry not in self.funcs:
            f = ctypes.c_void_p()
            self._check(self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, entry.encode()))
            self.funcs[entry] = f
        holders = [self._arg(a) for a in args]
        params = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        g = list(grid) + [1] * (3 - len(grid))
        b = list(block) + [1] * (3 - len(block))
        self._check(self.cu.cuLaunchKernel(self.funcs[entry], *g, *b, shared, stream, params, None))
        torch.cuda.synchronize()

    @staticmethod
    def _arg(a):
        import torch

        if isinstance(a, torch.Tensor):
            return ctypes.c_void_p(a.data_ptr())
        kind, v = a
        return {"i32": ctypes.c_int32, "i64": ctypes.c_int64, "f32": ctypes.c_float}[kind](v)


def i32(v):
    return ("i32", int(v))


def i64(v):
    return ("i64", int(v))


def f32(v):
    return ("f32", float(v))


def triton_launch(name: str, grid, args) -> None:
    rec = json.loads((BUILD_DIR / "dspark_dsl.json").read_text())["modules"][name]
    Cubin(name).launch(rec["entry"], grid, rec["block"], [*args, i64(0), i64(0)], rec["shared_mem"])


def suffix(block: int) -> str:
    return dm.block_suffix(block)


# ---------------------------------------------------------------------------
# CPU: manifest wiring
# ---------------------------------------------------------------------------


class TestBlockManifest(unittest.TestCase):
    def _round(self, block: int, max_seqs: int = 16):
        import gen

        m = gen.build_manifest(
            BUILD_DIR, gen._load_kv_scales(None), max_seqs=max_seqs, sms=SMS, shared_mem=SHARED_MEM, block_size=block
        )
        return m

    def test_round_shapes_and_modules(self):
        for block in BLOCKS:
            m = self._round(block)
            ns, suf = block - 1, suffix(block)
            self.assertEqual(m["programs"]["round"]["batch"]["rows"], block)
            self.assertEqual(m["buffers"]["verify_tokens"]["shape"], ["seqs", block])
            self.assertEqual(m["buffers"]["d.draft"]["shape"], ["seqs", ns])
            self.assertEqual(m["buffers"]["sconv.verify_raw"]["shape"][1], 16 * block)
            calls = m["programs"]["round"]["calls"]
            self.assertEqual(sum(c["op"] == "dspark_markov_fold_fp8_rs_sample" for c in calls), ns)
            self.assertEqual([c["op"] for c in calls if c["op"].startswith("rs_")], ["rs_rownorm", "rs_accept", "rs_resid"])
            for op in ("sconv_static_1024_pair_verify", "sconv_dynamic_pair_verify", "moe_combine_sconv_mlp_verify", "sconv_spec_commit_all"):
                self.assertEqual(m["ops"][op]["impl"]["launches"][0]["module"], f"sconv{suf}")
            for op in ("attn_prologue_swa_verify", "spec_swa_commit"):
                self.assertEqual(m["ops"][op]["impl"]["launches"][0]["module"], f"attn_prologue{suf}")
            for l in m["ops"]["dspark_attn_paged_sm120"]["impl"]["launches"]:
                self.assertEqual(l["module"], f"spec_round{suf}")
            entries = {l["entry"] for l in m["ops"]["attn_full_verify"]["impl"]["launches"]}
            e = am.VERIFY_ATTN_ENTRIES[block]
            self.assertEqual(entries, {e["full_split"], e["full_split_o3"], e["full_combine"]})
            for name in m["modules"]:
                if b := re.search(r"_b(\d+)$", name):
                    self.assertEqual(int(b[1]), block, name)

    def test_lm_head_m_tiles_cover_every_seqs(self):
        for block in BLOCKS:
            m = self._round(block, max_seqs=256)
            ns = block - 1
            caps = {"m8": 8, "m16": 16, "m16x": 16, "m32": 32, "m64": None}
            for seqs in range(1, 257):
                hits = [
                    l for l in m["ops"]["dspark_lm_head_fp8"]["impl"]["launches"]
                    if l["when"].get("min", 1) <= seqs <= l["when"].get("max", 1 << 30)
                ]
                self.assertEqual(len(hits), 1, (block, seqs))
                tile = re.search(r"_(m\d+x?)_", hits[0]["entry"])[1]
                cap = caps[tile]
                self.assertTrue(cap is None or seqs * ns <= cap, (block, seqs, tile))
                if cap is not None and cap > 8 and tile != "m16x":
                    self.assertGreater(seqs * ns, cap // 2, (block, seqs, tile))


# ---------------------------------------------------------------------------
# GPU: kernels
# ---------------------------------------------------------------------------


@unittest.skipUnless(RUN_GPU, "set KERN_RUN_GPU=1")
class TestBlockKernelsGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.g = torch.Generator().manual_seed(1234)

    def randn(self, *shape, scale=1.0, dtype=None):
        t = self.torch.randn(*shape, generator=self.g) * scale
        return t.to(dtype or self.torch.bfloat16).cuda()

    # ---- spec_round: drafter split-KV attention (ring + paged) -------------------------------------------------

    def _attn_ref(self, q, k_hist, v_hist, k_live, v_live, k_scale, v_scale, sm_scale):
        """q [L, 24, D]; k_hist / v_hist fp8-valued [P, 8, D] (unscaled); live [L, 8, D] bf16 -> [L, 24, D]."""
        torch = self.torch
        k = torch.cat([k_hist.float() * k_scale, k_live.float()], 0)
        v = torch.cat([v_hist.float() * v_scale, v_live.float()], 0)
        kk = k.repeat_interleave(3, dim=1)
        vv = v.repeat_interleave(3, dim=1)
        s = torch.einsum("qhd,khd->hqk", q.float(), kk) * sm_scale
        p = torch.softmax(s, dim=-1)
        return torch.einsum("hqk,khd->qhd", p, vv)

    def _run_drafter_attn(self, block: int, ring: bool, seqlens: list[int], splits: int):
        torch = self.torch
        H, HKV, D = 24, 8, 128
        seqs = len(seqlens)
        T = seqs * block
        qkv = self.randn(T, 5120, scale=0.5)
        k_scale, v_scale, sm_scale = 0.05, 0.03, D**-0.5
        mod = Cubin(f"spec_round{suffix(block)}")
        o_part = torch.zeros(splits, T, H, D, dtype=torch.float32, device="cuda")
        lse_part = torch.zeros(splits, T, H, dtype=torch.float32, device="cuda")
        lens = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
        hist = []
        if ring:
            window, seq_stride = 1024, 2 * 1024 * 2048
            cache = torch.zeros((seqs + 1) * seq_stride, dtype=torch.uint8)
            lines = torch.arange(1, seqs + 1, dtype=torch.int32, device="cuda")
            for i, L in enumerate(seqlens):
                prefix = max(L - block, 0)
                first = max(prefix - window, 0)
                kh = (torch.randn(prefix - first, HKV, D, generator=self.g) * 4).to(torch.float8_e4m3fn)
                vh = (torch.randn(prefix - first, HKV, D, generator=self.g) * 4).to(torch.float8_e4m3fn)
                base = (i + 1) * seq_stride
                ring_view = cache[base : base + window * 2048].view(window, 2, HKV * D)
                slots = torch.arange(first, prefix) % window
                ring_view[slots, 0] = kh.reshape(len(slots), HKV * D).view(torch.uint8)
                ring_view[slots, 1] = vh.reshape(len(slots), HKV * D).view(torch.uint8)
                hist.append((kh, vh))
            cache = cache.cuda()
            mod.launch(
                "kern_dspark_attn_ring_split_sm120", [splits, HKV, seqs], [128],
                [qkv, qkv[:, 3072:], qkv[:, 4096:], cache, lines, lens, o_part, lse_part,
                 f32(k_scale), f32(v_scale), f32(sm_scale), i64(5120), i64(5120), i64(5120), i64(seq_stride),
                 i32(T), i32(splits)],
            )
        else:
            page, page_bytes = 64, 2 * 8 * 64 * 128
            cols = max(-(-max(seqlens) // page), 1)
            n_pages = seqs * cols + 1
            cache = torch.zeros(n_pages * page_bytes, dtype=torch.uint8)
            perm = torch.randperm(n_pages - 1, generator=self.g) + 1
            table = perm[: seqs * cols].view(seqs, cols).to(torch.int32)
            pages = table.cuda()
            for i, L in enumerate(seqlens):
                prefix = max(L - block, 0)
                kh = (torch.randn(prefix, HKV, D, generator=self.g) * 4).to(torch.float8_e4m3fn)
                vh = (torch.randn(prefix, HKV, D, generator=self.g) * 4).to(torch.float8_e4m3fn)
                paged = cache.view(n_pages, 2, HKV, page, D)
                p = torch.arange(prefix)
                pg = table[i, p // page].long()
                paged[pg, 0, :, p % page] = kh.view(torch.uint8)
                paged[pg, 1, :, p % page] = vh.view(torch.uint8)
                hist.append((kh, vh))
            cache = cache.cuda()
            mod.launch(
                "kern_dspark_attn_paged_split_sm120", [splits, HKV, seqs], [128],
                [qkv, qkv[:, 3072:], qkv[:, 4096:], cache, pages, lens, o_part, lse_part,
                 f32(k_scale), f32(v_scale), f32(sm_scale), i64(5120), i64(5120), i64(5120), i64(cols),
                 i64(0), i64(page_bytes), i64(128), i64(64 * 128), i64(8 * 64 * 128), i32(T), i32(splits)],
            )
        out = torch.zeros(T, H * D, dtype=torch.bfloat16, device="cuda")
        mod.launch(f"kern_dspark_attn_paged_combine_s{splits}", [T, H], [32], [o_part, lse_part, out, i32(T)])
        errs = []
        for i, L in enumerate(seqlens):
            rows = slice(i * block, (i + 1) * block)
            n_live = min(L, block)
            q = qkv[rows, :3072].view(block, H, D)[:n_live].cpu()
            kl = qkv[rows, 3072:4096].view(block, HKV, D)[:n_live].cpu()
            vl = qkv[rows, 4096:5120].view(block, HKV, D)[:n_live].cpu()
            kh, vh = hist[i]
            ref = self._attn_ref(q, kh, vh, kl, vl, k_scale, v_scale, sm_scale)
            got = out[rows].view(block, H, D)[:n_live].float().cpu()
            errs.append(((got - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item())
        return max(errs)

    def test_drafter_attn_ring_and_paged(self):
        cases = [
            ([10, 11, 75, 300], 4),
            ([1100, 64 + 10, 2500], 5),
            ([17, 129, 640, 1033, 70, 2049, 10, 4000], 16),
            ([5000], 27),
        ]
        for block in BLOCKS:
            for ring in (True, False):
                for lens, splits in cases:
                    lens = [max(L, block) for L in lens]
                    with self.subTest(block=block, ring=ring, lens=lens, splits=splits):
                        err = self._run_drafter_attn(block, ring, lens, splits)
                        self.assertLess(err, 2e-2)

    # ---- sconv verify / spec commit -----------------------------------------------------------------------------

    def _sconv_setup(self, block, seqs, C):
        torch = self.torch
        T = seqs * block
        lines = torch.tensor([i + 1 for i in range(seqs)], dtype=torch.int32)
        lines[1] = 0  # null line: zero output
        pos = torch.tensor([[s * 3 + r for r in range(block)] for s in range(seqs)], dtype=torch.int64).view(-1)
        valid = torch.ones(T, dtype=torch.int32)
        valid[-1] = 0
        state = torch.zeros((seqs + 1) * SEQ_STATE_BYTES // 2, dtype=torch.bfloat16, device="cuda")
        stream_off = 7 * SCONV_VISIT_BYTES + 12288
        hist = self.randn(seqs + 1, 3, C)
        for s in range(seqs + 1):
            off = (s * SEQ_STATE_BYTES + stream_off) // 2
            state[off : off + 3 * C] = hist[s].reshape(-1)
        return T, lines, pos, valid, state, stream_off, hist

    def _taps(self, x, hist_line, p, r, s_first, lag):
        if p - lag < 0:
            return None
        if r - lag >= 0:
            return x[s_first + r - lag].float()
        return hist_line[3 + r - lag].float()

    def test_sconv_verify(self):
        torch = self.torch
        for block in BLOCKS:
            for kind in ("static", "mlp", "dynamic"):
                with self.subTest(block=block, kind=kind):
                    seqs, C = 5, (1024 if kind == "dynamic" else 2304)
                    T, lines, pos, valid, state, stream_off, hist = self._sconv_setup(block, seqs, C)
                    x = self.randn(T, C)
                    raw = torch.zeros(4, seqs * block, RAW_ROW, dtype=torch.bfloat16, device="cuda")
                    out = torch.full((T, C), 7.0, dtype=torch.bfloat16, device="cuda")
                    visit_raw_base, col_off = 2 * seqs * block * RAW_ROW, (2048 if kind != "dynamic" else 1024)
                    mod = Cubin(f"sconv{suffix(block)}")
                    common = [state, lines.cuda(), pos.cuda(), valid.cuda(), out, raw]
                    if kind == "static":
                        w = self.randn(C, 4, scale=0.5)
                        mod.launch("kern_sconv_static_verify", [T, -(-C // 1024)], [128],
                                   [x, w, *common, i32(C), i32(C), i64(stream_off), i64(visit_raw_base), i32(col_off)])
                    elif kind == "mlp":
                        w = self.randn(C, 4, scale=0.5)
                        res, add = self.randn(T, C), self.randn(T, C)
                        mod.launch("kern_sconv_static_mlp_verify", [T, -(-C // 1024)], [128],
                                   [x, w, *common, res, add, i32(C), i32(C), i64(stream_off), i64(visit_raw_base),
                                    i32(col_off), i32(1)])
                    else:
                        w_static, dyn = self.randn(4, C, scale=0.5), self.randn(T, 8, 4, scale=0.3)
                        mod.launch("kern_sconv_dynamic_verify", [T], [128],
                                   [x, w_static, dyn, *common, i32(C), i64(stream_off), i64(visit_raw_base),
                                    i32(col_off)])
                    xc, outc = x.cpu(), out.float().cpu()
                    dync = dyn.float().cpu() if kind == "dynamic" else None
                    rawc = raw.view(-1)[visit_raw_base:].view(-1, RAW_ROW)[:T, col_off : col_off + C].float().cpu()
                    for row in range(T):
                        s, r = divmod(row, block)
                        line = int(lines[s])
                        if line <= 0 or valid[row] == 0:
                            self.assertTrue(torch.all(outc[row] == 0), (row, "zero"))
                            continue
                        p = int(pos[row])
                        taps = [self._taps(xc, hist[line].cpu(), p, r, s * block, lag) for lag in range(4)]
                        taps = [t if t is not None else torch.zeros(C) for t in taps]
                        if kind == "dynamic":
                            wt = [w_static[lag].float().cpu() + dync[row, torch.arange(C) // 128, lag] for lag in range(4)]
                            y = (sum(taps[lag] * wt[lag] for lag in range(4)) + taps[0]) * 0.3333333432674408
                        else:
                            wc = w.float().cpu()
                            y = (sum(taps[3 - k] * wc[:, k] for k in range(4)) + taps[0]) * 0.4472135901451111
                            if kind == "mlp":
                                y = res[row].float().cpu() + add[row].float().cpu() + y.bfloat16().float()
                        torch.testing.assert_close(outc[row], y.bfloat16().float(), atol=2e-2, rtol=2e-2)
                        self.assertTrue(torch.equal(rawc[row], xc[row].float()), (row, "verify_raw"))

    def test_sconv_spec_commit_all(self):
        torch = self.torch
        widths, hist_off, raw_off = (1024, 1024, 2304, 2304), (0, 6144, 12288, 26112), (0, 1024, 2048, 4352)
        for block in BLOCKS:
            with self.subTest(block=block):
                max_seqs, seqs, visits = 6, 5, 3
                raw = self.randn(48, max_seqs * block, RAW_ROW)
                state = torch.zeros((seqs + 1) * SEQ_STATE_BYTES, dtype=torch.uint8, device="cuda")
                state.view(torch.bfloat16).normal_()
                before = state.clone()
                lines = torch.tensor([1, 2, 0, 4, 5], dtype=torch.int32)
                acc = torch.tensor([1, 2, 3, block, block - 1], dtype=torch.int32)
                valid = torch.ones(max_seqs * block, dtype=torch.int32)
                valid[3 * block] = 0
                Cubin(f"sconv{suffix(block)}").launch(
                    "kern_sconv_spec_commit_all", [seqs, visits, 3], [128],
                    [raw, state, lines.cuda(), acc.cuda(), valid.cuda(), i32(max_seqs)])
                exp = before.clone()
                for s in range(seqs):
                    line, n = int(lines[s]), int(acc[s])
                    if line <= 0 or valid[s * block] == 0:
                        continue
                    for v in range(visits):
                        for st in range(4):
                            C = widths[st]
                            base = line * SEQ_STATE_BYTES + v * SCONV_VISIT_BYTES + hist_off[st]
                            old = before[base : base + 6 * C].view(torch.bfloat16).view(3, C)
                            rows = []
                            for j in range(3):
                                src = n - 3 + j
                                rows.append(old[src + 3] if src < 0 else
                                            raw[v, s * block + src, raw_off[st] : raw_off[st] + C])
                            exp[base : base + 6 * C] = torch.stack(rows).view(-1).view(torch.uint8)
                self.assertTrue(torch.equal(state, exp))

    # ---- attn_prologue: SWA verify row -> seq, SWA spec commit -------------------------------------------------

    def test_attn_prologue_swa_verify_rows(self):
        """b10 with a null line on seq 1 == the 8-row build with every line live and seq 1's rows invalid
        (the block only enters through `lines[row / block]`)."""
        torch = self.torch
        seqs, block = 4, 10
        T = seqs * block
        q, r, k, v = self.randn(T, 3072), self.randn(T, 384), self.randn(T, 1024), self.randn(T, 1024)
        qs, rs, rel = self.randn(24, 128, scale=0.1), self.randn(24, 16, scale=0.1), self.randn(16, 1024, scale=0.1)
        ks, vs = torch.tensor([0.05], device="cuda"), torch.tensor([0.04], device="cuda")
        lines10 = torch.tensor([1, 0, 3, 4], dtype=torch.int32, device="cuda")
        valid10 = torch.ones(T, dtype=torch.int32, device="cuda")
        valid10[5] = 0
        valid8 = valid10.clone()
        valid8[block : 2 * block] = 0
        lines8 = torch.ones(T // 8 + 1, dtype=torch.int32, device="cuda")
        outs = []
        for mod, lines, valid in (("attn_prologue_b10", lines10, valid10), ("attn_prologue", lines8, valid8)):
            oq = torch.zeros(T, 24, 128, dtype=torch.bfloat16, device="cuda")
            orel = torch.zeros(T, 24, 1024, dtype=torch.bfloat16, device="cuda")
            sk = torch.full((T, 8, 128), 3, dtype=torch.uint8, device="cuda")
            sv = torch.full((T, 8, 128), 3, dtype=torch.uint8, device="cuda")
            Cubin(mod).launch("kern_attn_prologue_swa_verify", [T, 6], [256],
                              [q, r, k, v, qs, rs, rel, ks, vs, valid, lines, oq, orel, sk, sv,
                               i32(3072), i32(384), i32(1024), i32(1024)])
            outs.append((oq, orel, sk, sv))
        for a, b in zip(*outs):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.all(outs[0][2][block : 2 * block] == 0))

    def test_spec_swa_commit_all(self):
        torch = self.torch
        for block in BLOCKS:
            with self.subTest(block=block):
                max_seqs, seqs, n_swa = 5, 4, 40
                ksrc = torch.randint(0, 255, (n_swa, max_seqs * block, 8, 128), dtype=torch.uint8, generator=self.g).cuda()
                vsrc = torch.randint(0, 255, (n_swa, max_seqs * block, 8, 128), dtype=torch.uint8, generator=self.g).cuda()
                pos = torch.tensor([[1020 + s * 37 + r for r in range(block)] for s in range(max_seqs)], dtype=torch.int64)
                pos[2, 3] = -1
                lines = torch.tensor([1, 2, 3, 0], dtype=torch.int32)
                acc = torch.tensor([block, 1, block - 2, 4], dtype=torch.int32)
                valid = torch.ones(max_seqs * block, dtype=torch.int32)
                state = torch.zeros((seqs + 1) * SEQ_STATE_BYTES, dtype=torch.uint8, device="cuda")
                Cubin(f"attn_prologue{suffix(block)}").launch(
                    "kern_spec_swa_commit_all", [seqs, n_swa], [256],
                    [ksrc, vsrc, pos.view(-1).cuda(), lines.cuda(), acc.cuda(), valid.cuda(), state, i32(max_seqs)])
                exp = torch.zeros_like(state)
                for s in range(seqs):
                    line = int(lines[s])
                    if line <= 0:
                        continue
                    for j in range(int(acc[s])):
                        p = int(pos[s, j])
                        if p < 0:
                            continue
                        for swa in range(n_swa):
                            base = line * SEQ_STATE_BYTES + SWA_TARGET_OFFSET + swa * SWA_VISIT_BYTES
                            ring = exp[base : base + SWA_VISIT_BYTES].view(2, 8, 1024, 128)
                            ring[0, :, p & 1023] = ksrc[swa, s * block + j]
                            ring[1, :, p & 1023] = vsrc[swa, s * block + j]
                self.assertTrue(torch.equal(state, exp))

    # ---- Triton: Markov head + context store -------------------------------------------------------------------

    def test_skip_anchor_and_ctx_concat(self):
        torch = self.torch
        for block in BLOCKS:
            with self.subTest(block=block):
                seqs, ns, H = 6, block - 1, 2304
                x = self.randn(seqs * block, H)
                y = torch.zeros(seqs * ns, H, dtype=torch.bfloat16, device="cuda")
                triton_launch(f"dspark_skip_anchor{suffix(block)}", [seqs * ns, 3], [x, y])
                self.assertTrue(torch.equal(y.view(seqs, ns, H), x.view(seqs, block, H)[:, 1:]))
                f_rnn = self.randn(seqs, H)
                out = torch.zeros(seqs * ns, 2 * H, dtype=torch.bfloat16, device="cuda")
                triton_launch(f"dspark_markov_ctx_concat{suffix(block)}", [seqs * ns, 3], [y, f_rnn, out])
                exp = torch.cat([y, f_rnn.repeat_interleave(ns, 0)], 1)
                self.assertTrue(torch.equal(out, exp))

    def test_markov_gate_add(self):
        """Every b10 step == the 8-row build fed the same step's rows at step 0 of a 7-step layout."""
        torch = self.torch
        seqs, R = 5, 256
        ctx10 = self.randn(seqs, 9, 3 * R, dtype=torch.float32)
        part, state = self.randn(seqs, 3 * R, dtype=torch.float32), self.randn(seqs, R)
        for step in range(9):
            outs = []
            for name, ctx, st in (("dspark_markov_gate_add_b10", ctx10, step),
                                  ("dspark_markov_gate_add", ctx10[:, step : step + 1].repeat(1, 7, 1).contiguous(), 0)):
                o_state = torch.zeros(seqs, R, dtype=torch.bfloat16, device="cuda")
                latent = torch.zeros(seqs, R, dtype=torch.bfloat16, device="cuda")
                triton_launch(name, [seqs], [ctx, part, state, o_state, latent, i32(st)])
                outs.append((o_state, latent))
            self.assertTrue(torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]), step)

    def test_ctx_store_commit(self):
        torch = self.torch
        for block in BLOCKS:
            with self.subTest(block=block):
                seqs, W = 4, 1024
                T = seqs * block
                kv = self.randn(T, 2048, scale=0.3)
                count = torch.tensor([1, block, 3, block - 1], dtype=torch.int32)
                ks, vs = 0.5, 0.25
                kq = (kv[:, :1024].float() / ks).to(torch.float8_e4m3fn).view(torch.uint8)
                vq = (kv[:, 1024:].float() / vs).to(torch.float8_e4m3fn).view(torch.uint8)
                # ring (dspark_state lines)
                stride = 2 * W * 2048
                lines = torch.tensor([1, 2, 0, 3], dtype=torch.int32)
                pos = torch.tensor([[2000 + 50 * s + r for r in range(block)] for s in range(seqs)], dtype=torch.int64).view(-1)
                cache = torch.zeros((seqs + 1) * stride, dtype=torch.uint8, device="cuda")
                lens = torch.full((seqs,), 3000, dtype=torch.int32)
                triton_launch(f"dspark_ctx_store_ring_commit{suffix(block)}", [T, 4],
                              [kv, pos.cuda(), lines.cuda(), lens.cuda(), count.cuda(), cache,
                               f32(ks), f32(vs), i64(stride), i64(2048), i32(T)])
                exp = torch.zeros_like(cache)
                for row in range(T):
                    s, r = divmod(row, block)
                    if int(lines[s]) <= 0 or r >= int(count[s]):
                        continue
                    base = int(lines[s]) * stride + (int(pos[row]) % W) * 2048
                    exp[base : base + 1024], exp[base + 1024 : base + 2048] = kq[row], vq[row]
                self.assertTrue(torch.equal(cache, exp), "ring")
                # paged (kv state, layer offset 0)
                page, page_bytes = 64, 2 * 8 * 64 * 128
                slots = torch.randperm(4 * page, generator=self.g)[:T].to(torch.int32)
                slots[2] = -1
                valid = torch.ones(T, dtype=torch.int32)
                valid[block + 1] = 0
                kvc = torch.zeros(4 * page_bytes, dtype=torch.uint8, device="cuda")
                triton_launch(f"dspark_ctx_store_paged_commit{suffix(block)}", [T, 4],
                              [kv, slots.cuda(), valid.cuda(), count.cuda(), kvc, f32(ks), f32(vs),
                               i64(0), i64(page_bytes), i64(128), i64(64 * 128), i64(8 * 64 * 128), i64(2048), i32(T)])
                exp = torch.zeros_like(kvc)
                for row in range(T):
                    s, r = divmod(row, block)
                    sl = int(slots[row])
                    if r >= int(count[s]) or sl < 0 or valid[row] == 0:
                        continue
                    view = exp[(sl // page) * page_bytes : (sl // page + 1) * page_bytes].view(2, 8, page, 128)
                    view[0, :, sl % page] = kq[row].view(8, 128)
                    view[1, :, sl % page] = vq[row].view(8, 128)
                self.assertTrue(torch.equal(kvc, exp), "paged")


if __name__ == "__main__":
    unittest.main()
