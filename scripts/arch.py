# SPDX-License-Identifier: Apache-2.0
"""The build target: `INKLING_ARCH` (sm_120a or sm_103a), else kernels.toml [toolchain].arch."""

import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_TOOLCHAIN = tomllib.loads((ROOT / "kernels.toml").read_text())["toolchain"]

ARCHS = ("sm_120a", "sm_103a")
ARCH = os.environ.get("INKLING_ARCH") or _TOOLCHAIN["arch"]
if ARCH not in ARCHS:
    raise SystemExit(f"INKLING_ARCH={ARCH}: expected one of {', '.join(ARCHS)}")
ARCH_DIR = ARCH.rstrip("a")
SM103 = ARCH == "sm_103a"
TRITON_ARCH = int(ARCH_DIR.removeprefix("sm_"))
TRITON_TARGET = f"cuda:{TRITON_ARCH}:{_TOOLCHAIN['triton_warp_size']}"
BUILD_DIR = ROOT / "build" / ARCH_DIR


def builds_here(kernel: dict) -> bool:
    """Whether a kernels.toml entry is built for ARCH: every arch unless it names its `archs`."""
    return ARCH in kernel.get("archs", ARCHS)


def pinned_sha(kernel: dict) -> str | None:
    """The cubin sha256 kernels.toml pins for ARCH (`sha256.<arch> = "..."`)."""
    return kernel.get("sha256", {}).get(ARCH)


def pin_sha(toml_text: str, name: str, sha: str) -> str:
    """kernels.toml text with `sha256.<ARCH>` of kernel `name` set to `sha`."""
    head = f'[kernels."{name}"]\n'
    key = f"sha256.{ARCH}"
    i = toml_text.index(head)
    j = toml_text.find("\n[", i + len(head))
    j = len(toml_text) if j < 0 else j + 1
    block = re.sub(rf'{re.escape(key)} = "[0-9a-f]*"\n', "", toml_text[i:j])
    return toml_text[:i] + block.replace(head, f'{head}{key} = "{sha}"\n', 1) + toml_text[j:]

# The target GPU's SM count and per-block dynamic shared memory: GB300 / RTX PRO 5000 Blackwell.
SMS, SHARED_MEM = (152, 232448) if SM103 else (110, 101376)
