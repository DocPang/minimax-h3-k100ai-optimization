#!/usr/bin/env bash
set -euo pipefail

: "${H3_ROOT:?set H3_ROOT to the public H3 working directory}"
: "${H3_IMAGE:=harbor.sourcefind.cn:5443/dcu/admin/base/custom:vllm018-ubuntu22.04-dtk26.04-qwen3.6-20260423}"
: "${H3_VISIBLE_DEVICES:=0,1}"
: "${H3_PORT:=18192}"
: "${H3_CONTAINER:=h3-k100ai}"
: "${H3_DUAL_MIN_SEQ:=10000}"
: "${H3_EXTRA_PYTHONPATH:=}"

COMFYUI="${H3_COMFYUI:-$H3_ROOT/ComfyUI}"
OVERLAY="${H3_OVERLAY:-$H3_ROOT/pydeps_k100ai}"
RUNTIME_OVERLAY="${H3_RUNTIME_OVERLAY:-$H3_ROOT/runtime_overlay}"
OUTPUT="$H3_ROOT/output"
TEMP="$H3_ROOT/temp"
INPUT="$H3_ROOT/input"
USER_DIR="$H3_ROOT/user"
TRITON_CACHE="$H3_ROOT/cache/triton"
INDUCTOR_CACHE="$H3_ROOT/cache/inductor"

mkdir -p "$OUTPUT" "$TEMP" "$INPUT" "$USER_DIR" "$TRITON_CACHE" "$INDUCTOR_CACHE"

if [[ ! -d "$COMFYUI" ]]; then
  echo "ComfyUI not found: $COMFYUI" >&2
  exit 2
fi
if [[ ! -d "$OVERLAY/comfy_kitchen" ]]; then
  echo "K100AI comfy-kitchen overlay not found: $OVERLAY" >&2
  exit 2
fi

PY_PATH="$OVERLAY"
if [[ -d "$RUNTIME_OVERLAY" ]]; then
  PY_PATH="$PY_PATH:$RUNTIME_OVERLAY"
fi
if [[ -n "$H3_EXTRA_PYTHONPATH" ]]; then
  PY_PATH="$PY_PATH:$H3_EXTRA_PYTHONPATH"
fi

docker rm -f "$H3_CONTAINER" >/dev/null 2>&1 || true

docker run -d \
  --name "$H3_CONTAINER" \
  --network host \
  --shm-size 16g \
  --privileged \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  --security-opt label=disable \
  -e HIP_VISIBLE_DEVICES="$H3_VISIBLE_DEVICES" \
  -e HSA_VISIBLE_DEVICES="$H3_VISIBLE_DEVICES" \
  -e H3_DUAL_GPU_ATTENTION=1 \
  -e H3_DUAL_GPU_ATTN_MIN_SEQ="$H3_DUAL_MIN_SEQ" \
  -e H3_DUAL_GPU_ATTN_REMOTE=1 \
  -e H3_DUAL_GPU_QKV=1 \
  -e PYTHONPATH="$PY_PATH" \
  -e TRITON_CACHE_DIR="$TRITON_CACHE" \
  -e TORCHINDUCTOR_CACHE_DIR="$INDUCTOR_CACHE" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$H3_ROOT:$H3_ROOT:rslave" \
  --entrypoint bash \
  "$H3_IMAGE" -lc "
    cd '$COMFYUI'
    exec python3 main.py \\
      --listen 127.0.0.1 \\
      --port '$H3_PORT' \\
      --disable-auto-launch \\
      --disable-xformers \\
      --use-pytorch-cross-attention \\
      --enable-triton-backend \\
      --disable-api-nodes \\
      --disable-all-custom-nodes \\
      --output-directory '$OUTPUT' \\
      --temp-directory '$TEMP' \\
      --input-directory '$INPUT' \\
      --user-directory '$USER_DIR'
  "

echo "Started $H3_CONTAINER on http://127.0.0.1:$H3_PORT"
echo "Physical K100AI devices exposed through HIP_VISIBLE_DEVICES=$H3_VISIBLE_DEVICES"
echo "Inside the container, the first visible device is local cuda:0 and the second is remote cuda:1."
