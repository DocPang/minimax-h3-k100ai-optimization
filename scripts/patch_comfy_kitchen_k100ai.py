#!/usr/bin/env python3
"""Create a K100AI-optimized comfy-kitchen overlay.

Tested against the comfy-kitchen 0.2.26-era Triton quantization layout used by
this project. The script never edits the source package in place.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-package",
        required=True,
        help="Path to the source comfy_kitchen package directory",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Overlay root to create; comfy_kitchen/ will be copied here",
    )
    parser.add_argument(
        "--patch",
        default=str(
            Path(__file__).resolve().parents[1]
            / "patches"
            / "comfy_kitchen_0.2.26_k100ai.patch"
        ),
        help="Unified patch to apply",
    )
    args = parser.parse_args()

    src = Path(args.source_package).resolve()
    out_root = Path(args.output).resolve()
    dst = out_root / "comfy_kitchen"
    patch_file = Path(args.patch).resolve()

    if not src.is_dir():
        raise SystemExit(f"source package not found: {src}")
    if not (src / "backends/triton/quantization.py").is_file():
        raise SystemExit(
            "source package does not contain backends/triton/quantization.py"
        )
    if not patch_file.is_file():
        raise SystemExit(f"patch not found: {patch_file}")

    if dst.exists():
        shutil.rmtree(dst)
    out_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)

    subprocess.run(
        ["patch", "--batch", "--forward", "-p0", "-i", str(patch_file)],
        cwd=out_root,
        check=True,
    )

    q = dst / "backends/triton/quantization.py"
    text = q.read_text()
    required = [
        "_k100ai_exact_quantize_int8_rowwise",
        "_k100ai_aiter_config",
        "_k100ai_apply_input_act",
        "libdevice.nearbyint",
    ]
    missing = [token for token in required if token not in text]
    if missing:
        raise SystemExit(f"patch applied but expected markers are missing: {missing}")

    print(f"created overlay: {out_root}")
    print(f"patched file:    {q}")
    print("Add the overlay root to the front of PYTHONPATH before starting ComfyUI.")


if __name__ == "__main__":
    main()
