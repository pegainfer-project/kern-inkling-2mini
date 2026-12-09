# SPDX-License-Identifier: Apache-2.0
"""Distribution test for the rejection-sampling verify kernels in spec_markov_rows.

One draft step over V = 1000 with a synthetic FP8 fold and a fixed target row p. Many sequences with distinct
seeds share the inputs, so the drafter's tokens must follow q = softmax(y / T), the first emitted token must
follow p (after min-p), and the acceptance rate must be sum(min(p, q)).

  KERN_RUN_GPU=1 python -m unittest tests/unit/test_rs_verify.py
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from arch import BUILD_DIR  # noqa: E402

RUN_GPU = os.environ.get("KERN_RUN_GPU") == "1"
CUBIN = BUILD_DIR / "spec_markov_rows.cubin"

V, VP, RANK, STEPS, BLOCK, CTAS, RCTAS = 1000, 1024, 256, 1, 2, 220, 32
SEQS, REPS, SOFTCAP = 4096, 64, 30.0
MIN_P_VALUE = 1e-3


class _Module:
    def __init__(self, path: Path):
        import torch

        torch.empty(1, device="cuda")
        self.cu = ctypes.CDLL("libcuda.so.1")
        self.mod = ctypes.c_void_p()
        self._ck(self.cu.cuModuleLoad(ctypes.byref(self.mod), str(path).encode()), f"load {path}")

    def _ck(self, rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{what}: CUDA error {rc}")

    def launch(self, name: str, grid, block, args) -> None:
        import torch

        fn = ctypes.c_void_p()
        self._ck(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode()), name)
        vals = [
            ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor)
            else ctypes.c_float(a) if isinstance(a, float)
            else ctypes.c_int(a)
            for a in args
        ]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._ck(self.cu.cuLaunchKernel(fn, *grid, *block, 0, stream, ptrs, None), name)


def _chi2_pvalue(counts, expected_p) -> float:
    n = counts.sum().item()
    exp = expected_p * n
    keep = exp > 5
    chi = (((counts.double() - exp) ** 2) / exp)[keep].sum().item()
    k = int(keep.sum().item()) - 1
    z = ((chi / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def _sample(mod: _Module, temp: float, min_p: float):
    """Returns (q, p after min-p, draft counts, first-token counts, accepted, logq max error)."""
    import torch

    dev, S = "cuda", SEQS
    g = torch.Generator(device=dev).manual_seed(1)
    latent = (torch.randn(RANK, generator=g, device=dev) * 0.5).to(torch.bfloat16).expand(S, RANK).contiguous()
    w = (torch.randn(VP, RANK, generator=g, device=dev) * 0.08).to(torch.float8_e4m3fn)
    wscale = torch.ones(VP, device=dev)
    bias = torch.zeros(VP, device=dev, dtype=torch.bfloat16)
    base = (torch.randn(VP, generator=g, device=dev) * 1.5).to(torch.bfloat16).expand(S, STEPS, VP).contiguous()
    y = torch.zeros(S, STEPS, VP, device=dev, dtype=torch.bfloat16)
    t = torch.full((S,), temp, device=dev)
    pos = torch.zeros(S, device=dev, dtype=torch.int32)
    pk, pz, pm, ps = (torch.empty(S, CTAS, device=dev) for _ in range(4))
    pi = torch.empty(S, CTAS, device=dev, dtype=torch.int32)
    draft = torch.empty(S, STEPS, device=dev, dtype=torch.int64)
    logq = torch.empty(S, STEPS, device=dev)
    lse2 = torch.empty(S, STEPS, device=dev)

    p_row = torch.zeros(VP, device=dev, dtype=torch.float64)
    p_row[:V] = torch.softmax(torch.randn(V, generator=g, device=dev, dtype=torch.float64) * 2.0, 0)
    probs = p_row.float().expand(S * BLOCK, VP).contiguous()
    row_t = torch.full((S * BLOCK,), temp, device=dev)
    row_mp = torch.full((S * BLOCK,), min_p, device=dev)
    rownorm = torch.empty(S * BLOCK, 2, device=dev)
    tokens = torch.empty(S, BLOCK, device=dev, dtype=torch.int64)
    rej = torch.empty(S, device=dev, dtype=torch.int32)
    rk = torch.empty(S, RCTAS, device=dev)
    ri = torch.empty(S, RCTAS, device=dev, dtype=torch.int32)

    out_counts = torch.zeros(VP, device=dev, dtype=torch.int64)
    draft_counts = torch.zeros(VP, device=dev, dtype=torch.int64)
    accepted = 0
    for r in range(REPS):
        seed = torch.arange(S, device=dev, dtype=torch.int64) + r * S + 12345
        tokens.fill_(-1)
        mod.launch("kern_markov_fold_fp8_rs_sample_partial", (CTAS, 1, 1), (256, 1, 1),
                   [latent, w, wscale, bias, base, y, t, seed, pos, pk, pi, pz, pm, ps, S, 0, SOFTCAP, VP, V, STEPS])
        mod.launch("kern_markov_rs_sample_final_pdl", (S, 1, 1), (256, 1, 1),
                   [pk, pi, pz, pm, ps, t, draft, STEPS, logq, lse2, 0, STEPS, CTAS])
        mod.launch("kern_rs_rownorm", (S * BLOCK, 1, 1), (256, 1, 1), [probs, row_t, row_mp, rownorm, VP])
        mod.launch("kern_rs_accept", ((S + 127) // 128, 1, 1), (128, 1, 1),
                   [draft, logq, probs, rownorm, tokens, t, seed, pos, rej, S, STEPS, BLOCK, VP])
        mod.launch("kern_rs_resid_partial", (S, RCTAS, 1), (256, 1, 1),
                   [y, probs, rownorm, lse2, t, seed, pos, rej, rk, ri, VP, V, STEPS, BLOCK])
        mod.launch("kern_rs_resid_final_pdl", (S, 1, 1), (256, 1, 1), [rk, ri, t, rej, tokens, BLOCK, STEPS, RCTAS])
        torch.cuda.synchronize()
        assert (tokens[:, 0] >= 0).all(), "row 0 not written"
        out_counts += torch.bincount(tokens[:, 0], minlength=VP)
        draft_counts += torch.bincount(draft[:, 0], minlength=VP)
        accepted += (rej > 0).sum().item()

    q = torch.zeros(VP, device=dev, dtype=torch.float64)
    q[:V] = torch.softmax(y[0, 0, :V].double() / temp, 0)
    p = p_row.clone()
    if min_p > 0:
        p[p < p.max() * min_p] = 0
        p /= p.sum()
    logq_err = (logq[:, 0].double() - torch.log(q[draft[:, 0]])).abs().max().item()
    return q.cpu(), p.cpu(), draft_counts.cpu(), out_counts.cpu(), accepted, logq_err


@unittest.skipUnless(RUN_GPU, "set KERN_RUN_GPU=1")
class TestRsVerifyDistribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _Module(CUBIN)

    def _check(self, temp: float, min_p: float) -> None:
        import torch

        q, p, draft_counts, out_counts, accepted, logq_err = _sample(self.mod, temp, min_p)
        n = SEQS * REPS
        expected_accept = torch.minimum(p, q).sum().item()
        sigma = math.sqrt(expected_accept * (1 - expected_accept) / n)
        self.assertLess(abs(accepted / n - expected_accept), 5 * sigma + 1e-3)
        self.assertLess(logq_err, 1e-4)
        self.assertEqual(out_counts[p == 0].sum().item(), 0)
        self.assertGreater(_chi2_pvalue(draft_counts, q), MIN_P_VALUE, "draft tokens do not follow q")
        self.assertGreater(_chi2_pvalue(out_counts, p), MIN_P_VALUE, "emitted tokens do not follow p")
        self.assertLess(_chi2_pvalue(out_counts, q), MIN_P_VALUE, "control: emitted tokens should not follow q")

    def test_t1(self):
        self._check(1.0, 0.0)

    def test_t07(self):
        self._check(0.7, 0.0)

    def test_t1_min_p(self):
        self._check(1.0, 0.05)


def _qmax(mod: _Module, temp: float):
    """The qmax fold against the plain one: (draft, logq, lse2 equal, max |lqmax - log max softmax(y)|)."""
    import torch

    dev, S = "cuda", SEQS
    g = torch.Generator(device=dev).manual_seed(2)
    latent = (torch.randn(S, RANK, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    w = (torch.randn(VP, RANK, generator=g, device=dev) * 0.08).to(torch.float8_e4m3fn)
    wscale = torch.ones(VP, device=dev)
    bias = torch.zeros(VP, device=dev, dtype=torch.bfloat16)
    base = (torch.randn(S, STEPS, VP, generator=g, device=dev) * 1.5).to(torch.bfloat16)
    t = torch.full((S,), temp, device=dev)
    seed = torch.arange(S, device=dev, dtype=torch.int64) + 777
    pos = torch.zeros(S, device=dev, dtype=torch.int32)

    def run(q: bool):
        y = torch.zeros(S, STEPS, VP, device=dev, dtype=torch.bfloat16)
        pk, pz, pm, ps, ps1 = (torch.empty(S, CTAS, device=dev) for _ in range(5))
        pi = torch.empty(S, CTAS, device=dev, dtype=torch.int32)
        draft = torch.empty(S, STEPS, device=dev, dtype=torch.int64)
        logq, lse2, lqmax = (torch.zeros(S, STEPS, device=dev) for _ in range(3))
        head = [latent, w, wscale, bias, base, y, t, seed, pos, pk, pi, pz, pm, ps]
        tail = [S, 0, SOFTCAP, VP, V, STEPS]
        if q:
            mod.launch("kern_markov_fold_fp8_rs_sample_qmax_partial", (CTAS, 1, 1), (256, 1, 1), head + [ps1] + tail)
            mod.launch("kern_markov_rs_sample_final_qmax_pdl", (S, 1, 1), (256, 1, 1),
                       [pk, pi, pz, pm, ps, t, draft, STEPS, logq, lse2, lqmax, ps1, 0, STEPS, CTAS])
        else:
            mod.launch("kern_markov_fold_fp8_rs_sample_partial", (CTAS, 1, 1), (256, 1, 1), head + tail)
            mod.launch("kern_markov_rs_sample_final_pdl", (S, 1, 1), (256, 1, 1),
                       [pk, pi, pz, pm, ps, t, draft, STEPS, logq, lse2, 0, STEPS, CTAS])
        torch.cuda.synchronize()
        return draft[:, 0], logq[:, 0], lse2[:, 0], lqmax[:, 0], y[:, 0, :V]

    d0, l0, e0, _, _ = run(False)
    d1, l1, e1, lq, y = run(True)
    ref = torch.log_softmax(y.double(), -1).max(-1).values
    return torch.equal(d0, d1) and torch.equal(l0, l1) and torch.equal(e0, e1), (lq.double() - ref).abs().max().item()


@unittest.skipUnless(RUN_GPU, "set KERN_RUN_GPU=1")
class TestQmax(unittest.TestCase):
    """The branch round's fold also gives log max q at T = 1 whatever the request's temperature, and leaves the
    draft, log q and lse2 as the plain fold has them."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _Module(CUBIN)

    def test_temperatures(self):
        for temp in (1.0, 0.7, 0.0):
            with self.subTest(temp=temp):
                same, err = _qmax(self.mod, temp)
                self.assertTrue(same)
                self.assertLess(err, 1e-4)


if __name__ == "__main__":
    unittest.main()
