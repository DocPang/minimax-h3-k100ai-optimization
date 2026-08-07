# Reproduction guide

This guide targets **Hygon K100AI / gfx928**. K100AI and K100 are different products.

## 1. Prerequisites

Recommended hardware:

- 2 × Hygon K100AI for the full dual-GPU path;
- peer access between the selected accelerators;
- enough host RAM for MiniMax H3, Qwen3-VL and ComfyUI runtime caching.

A single K100AI can still use the INT8/Triton optimizations, but not the dual QKV/Attention path.

Recommended software baseline used during development:

```text
Ubuntu 22.04 container base
DTK 26.04 family
Torch 2.10.0
Triton 3.5.0
HIP runtime reported by Torch: 6.3.26093
ComfyUI public reproduction target: bdcb886a4705a03cf40f4a7226de9fc7c059fc90
```

Tested SourceFind runtime image:

```text
harbor.sourcefind.cn:5443/dcu/admin/base/custom:vllm018-ubuntu22.04-dtk26.04-qwen3.6-20260423
```

SourceFind reference:

https://developer.sourcefind.cn/codes/modelzoo/qwen3.6

## 2. Obtain MiniMax H3 / ComfyUI assets

Upstream H3 model repository:

https://huggingface.co/MiniMaxAI/MiniMax-H3

ComfyUI:

https://github.com/Comfy-Org/ComfyUI

Use the official H3 sampler-fix commit for the public reproduction path:

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git "$H3_ROOT/ComfyUI"
git -C "$H3_ROOT/ComfyUI" checkout bdcb886a4705a03cf40f4a7226de9fc7c059fc90
```

The dual-K100AI patch script also replaces the in-place RMS+RoPE helper with the functionally equivalent out-of-place helper required by the tested K100AI/ROCm eager backend.

ComfyUI workflow templates:

https://github.com/Comfy-Org/workflow_templates

The tested INT8 ConvRot diffusion checkpoint and Qwen3-VL 32B H3 text encoder came from ModelScope:

`Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot`

https://www.modelscope.cn/models/Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot

Download the exact files used by the benchmark path:

```bash
python3 -m pip install modelscope
python3 - <<'PY'
from modelscope import snapshot_download
snapshot_download(
    "Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot",
    local_dir="/opt/minimax-h3-k100ai/model-download",
    allow_patterns=[
        "MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ],
)
PY
```

Files:

```text
MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
```

Place the diffusion checkpoint under the ComfyUI diffusion-model directory and the Qwen3-VL file under the text-encoder directory. Use the corresponding MiniMax H3 video/audio VAE files expected by the official ComfyUI H3 workflow.

Model weights are not redistributed by this repository.

## 3. Build the non-Torch runtime overlay

Do **not** run the upstream ComfyUI `requirements.txt` directly against the tested DTK image: it includes `torch`, `torchvision`, `torchaudio` and `comfy-kitchen`, which can replace the K100AI-specific runtime.

Instead build the non-Torch overlay:

```bash
bash scripts/build_runtime_overlay.sh "$H3_ROOT/runtime_overlay"
```

The tested SourceFind image does not include `torchaudio`. The repository therefore installs a minimal H3-only import stub so ComfyUI can load without replacing the DTK Torch build. Standard MiniMax H3 generation and native H3 video/audio VAE decode do not depend on torchaudio.

If you need **external reference-audio resampling, Whisper/other audio encoders, LTX/Wan audio helpers, MelSpectrogram transforms, or other torchaudio-dependent nodes**, install a torchaudio build explicitly matched to your DTK Torch runtime and remove the stub.

## 4. Suggested public directory layout

Use any paths you prefer. The scripts use environment variables so private/local paths are not required.

Example:

```text
/opt/minimax-h3-k100ai/
├── ComfyUI/
├── models/
├── pydeps_k100ai/
├── input/
├── output/
├── temp/
├── user/
└── caches/
```

Set:

```bash
export H3_ROOT=/opt/minimax-h3-k100ai
export H3_COMFYUI=$H3_ROOT/ComfyUI
```

## 5. comfy-kitchen requirement

The retained INT8 optimization patches the Triton quantization backend used by the ComfyUI native INT8 ConvRot path.

Development was performed against a K100AI/gfx928 build of the comfy-kitchen 0.2.26-era backend layout. The exact base wheel used in the final experiments was:

```text
comfy_kitchen-0.2.26-cp310-cp310-linux_x86_64.whl
SHA256: 17acdf68f4bae2e077621ae3c220c39062d5e4614dc60670eca1db780c11e036
```

That K100AI/gfx928 wheel is **not redistributed by this repository**. The public patch was validated against the unpacked `comfy_kitchen` package from that wheel. PyPI's public release history may not expose the same K100AI-specific binary build, so do not assume that an arbitrary wheel with a similar version string is byte-identical. If your `backends/triton/quantization.py` differs, inspect or port the patch instead of forcing it.

The patch script intentionally creates an overlay instead of modifying your installed package in place:

```bash
python scripts/patch_comfy_kitchen_k100ai.py \
  --source-package /path/to/site-packages/comfy_kitchen \
  --output "$H3_ROOT/pydeps_k100ai"
```

The overlay performs:

- gfx928 `rint -> nearbyint` compatibility;
- exact row-wise INT8 quantization;
- exact INT8 accumulation/scaling path;
- selected K100AI-tuned W8A8 kernels;
- exact BF16 SwiGLU.

Validate the overlay before starting H3:

```bash
PYTHONPATH="$H3_ROOT/pydeps_k100ai" \
python scripts/benchmark_exact_rowwise_quant.py
```

## 6. Apply dual-K100AI H3 patches

Back up your ComfyUI checkout first.

Patch attention:

```bash
python scripts/patch_h3_dual_gpu_attention.py \
  --model-py "$H3_COMFYUI/comfy/ldm/minimax/model.py"
```

Patch QKV + attention:

```bash
python scripts/patch_h3_dual_gpu_qkv.py \
  --model-py "$H3_COMFYUI/comfy/ldm/minimax/model.py"
```

The scripts create backups before changing the target file.

## 7. Verify topology before enabling dual execution

Run:

```bash
HIP_VISIBLE_DEVICES=0,1 \
PYTHONPATH="$H3_ROOT/pydeps_k100ai" \
python scripts/benchmark_dual_gpu_attention.py
```

Required conditions:

- `torch.cuda.device_count() >= 2`;
- peer access reports true;
- remote-copy bandwidth is high enough that long-sequence attention wins after transfer overhead.

Do not assume every physical pair has identical P2P behavior. On multi-accelerator servers, adjacent/topologically close devices may perform better.

## 8. Start H3

Example:

```bash
export H3_ROOT=/opt/minimax-h3-k100ai
export H3_IMAGE=harbor.sourcefind.cn:5443/dcu/admin/base/custom:vllm018-ubuntu22.04-dtk26.04-qwen3.6-20260423
export H3_VISIBLE_DEVICES=0,1
export H3_MAIN_DEVICE=0
export H3_REMOTE_DEVICE=1
export H3_PORT=18192

bash scripts/start_h3_k100ai.sh
```

The launcher enables:

```text
H3_DUAL_GPU_ATTENTION=1
H3_DUAL_GPU_QKV=1
```

and keeps the K100AI-tuned comfy-kitchen overlay first in `PYTHONPATH`.

## 9. Recommended H3 settings

For the final Standard path:

```text
sampler: res_multistep
scheduler: simple
VAE spatial tile: <=256
```

Typical quality/throughput choices:

```text
12 steps: normal production
20 steps: high-quality / benchmark
```

This repository does not recommend the experimental 4-step Turbo LoRA path as the default because its color/texture distribution differs visibly from Standard H3.

## 10. Validate numerical correctness

### Linear layers

Run the real-shape validator for the shapes you intend to use:

```bash
PYTHONPATH="$H3_ROOT/pydeps_k100ai" \
python scripts/validate_h3_linear_case.py
```

Do not accept a kernel solely because it is faster. Compare the final BF16 output against the trusted path.

### Media output

Generate the same workflow twice with the same seed, once with the reference path and once with the optimized path.

Then:

```bash
python scripts/compare_media_outputs.py optimized.mp4 reference.mp4
```

For critical changes, compare decoded frames/PCM and codec packet payloads rather than MP4 file hashes; container metadata can change without changing media content.

## 11. VAE warning

Do **not** copy the old experiment that increased H3 VAE spatial tile size to 768/full-frame decode.

The final control-variable result showed that this setting created visible 16×16 grid artifacts even when the sampling latent was unchanged.

Keep:

```text
tile_size <= 256
```

unless you independently prove a different setting safe.

## 12. Rollback

Before patching, keep:

- the original comfy-kitchen package;
- the original ComfyUI `comfy/ldm/minimax/model.py`;
- a reference launcher with dual execution disabled.

To disable dual execution without changing code:

```bash
export H3_DUAL_GPU_ATTENTION=0
export H3_DUAL_GPU_QKV=0
```

To remove the optimized comfy-kitchen backend, remove its overlay directory from `PYTHONPATH`.

## 13. Reproducibility notes

The earliest experiments used an older ComfyUI checkout with H3 support backported locally. The public release no longer depends on that private snapshot: the H3 dual-GPU patch scripts are statically validated against official ComfyUI commit `bdcb886a4705a03cf40f4a7226de9fc7c059fc90`. Upstream ComfyUI/comfy-kitchen evolution can still require patch adjustments, so pin the versions above when reproducing the published numbers.

When reporting results, include:

```text
K100AI count and device pair
DTK version
Torch version
Triton version
ComfyUI commit
comfy-kitchen source/version
H3 checkpoint filename
text encoder filename
resolution
frame count
step count
sampler/scheduler
VAE tile size
```
