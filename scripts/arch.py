# SPDX-License-Identifier: Apache-2.0
"""The build target, read once from kernels.toml [toolchain]."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_TOOLCHAIN = tomllib.loads((ROOT / "kernels.toml").read_text())["toolchain"]

ARCH = _TOOLCHAIN["arch"]
ARCH_DIR = ARCH.rstrip("a")
TRITON_ARCH = _TOOLCHAIN["triton_arch"]
TRITON_TARGET = f"cuda:{TRITON_ARCH}:{_TOOLCHAIN['triton_warp_size']}"
BUILD_DIR = ROOT / "build" / ARCH_DIR
