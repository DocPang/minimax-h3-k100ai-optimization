#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${H3_RUNTIME_OVERLAY:-$PWD/runtime_overlay}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$OUT"

# Keep the DTK-provided Torch/Triton stack. This requirements file intentionally
# excludes torch, torchvision, torchaudio and comfy-kitchen.
"$PYTHON_BIN" -m pip install \
  --no-deps \
  --target "$OUT" \
  -r "$ROOT/requirements-no-torch.txt"

# The tested SourceFind image has no torchaudio. Standard H3 generation and its
# native MiniMax video/audio VAE decode do not need it, but ComfyUI imports
# modules that reference torchaudio at module load time. Install the explicit
# H3-only stub unless the caller already supplied a compatible torchaudio.
rm -rf "$OUT/torchaudio"
cp -R "$ROOT/runtime_stubs/torchaudio" "$OUT/torchaudio"

cat <<EOF
Runtime overlay created at:
  $OUT

Prepend it to PYTHONPATH, but keep the K100AI comfy-kitchen overlay before it:
  export PYTHONPATH=/path/to/pydeps_k100ai:$OUT

NOTE: the bundled torchaudio stub supports import only. Install a DTK-Torch-
compatible torchaudio build if you need external audio resampling/encoders.
EOF
