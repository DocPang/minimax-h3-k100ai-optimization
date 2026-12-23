# MiniMax H3 optimization for Hygon K100AI

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE_SCOPE.md)


[**中文**](#zh-cn) · [**English**](#english)

> MiniMax H3 INT8 ConvRot inference optimization, exact-kernel patches, dual-GPU QKV/Attention parallelism, and reproducible benchmarks for **Hygon K100AI / gfx928**.
>
> **K100AI and K100 are different accelerator models.** This repository was developed and validated on **K100AI only**.

<a id="zh-cn"></a>

# 中文

## 1. 做了哪些优化

最终推荐方案保持 **MiniMax H3 Standard** 的采样行为，不依赖 4 步 Turbo LoRA。保留下来的优化只有这些：

1. **gfx928 Triton INT8 兼容修复**
   - 适配 DTK/Triton 中 `libdevice.nearbyint` 路径，使 H3 INT8 量化核能在 K100AI / gfx928 正常编译执行。

2. **数值顺序一致的 W8A8 动态量化**
   - BF16 逐行 absmax 用 Triton 加速；
   - 保留原 FP32 `max / 127` 和缩放顺序；
   - INT8 数据与 scale 在验证路径中逐元素一致，避免扩散过程因微小误差产生画面漂移。

3. **针对 H3 真实形状的 W8A8 GEMM 调度**
   - 不使用通用小矩阵 benchmark 决策；
   - 按 H3 实际 packed sequence 和 `(M,K,N)` 形状选择 K100AI/gfx928 专用 kernel；
   - 不适合的形状自动回退到精确路径。

4. **精确 Triton SwiGLU**
   - 保持 PyTorch BF16 截断顺序；
   - 在 H3 实际 MLP 形状上降低 SwiGLU 开销，同时保持逐元素一致。

5. **双 K100AI Attention Head 并行**
   - H3 的 56 个 Attention Head 拆成 28 + 28；
   - 两张 K100AI 独立计算各自 Head 的 Attention；
   - 按原 Head 顺序拼接，不需要跨卡 reduction。

6. **双 K100AI QKV + Attention 并行**
   - QKV INT8 权重按 Head 预切分并缓存到两张卡；
   - 第二张卡接收输入 activation，而不是完整 Q/K/V；
   - 在远端完成半组 QKV、RMS/RoPE 和 Attention 后，只把 Attention 结果传回主卡。

7. **VAE 安全保护**
   - H3 视频 VAE 空间 `tile_size` 固定为 `<=256`；
   - 更大的 tile 虽然解码更快，但实测会产生规则 16×16 网格伪影和明显的时间接缝。

---

## 2. 最终性能

### 768 × 432，124 帧，24 fps，20 steps

| 路径 | Sampling | 平均单步 | End-to-end |
|---|---:|---:|---:|
| 初始可运行 H3 | ~385.6 s | ~19.28 s/step | ~423 s |
| 单 K100AI kernel 优化 | ~346.6 s | ~17.33 s/step | ~402.5 s |
| **双 K100AI QKV + Attention** | **~166.8 s** | **~8.34 s/step** | **~179.7 s** |

相对初始版本：

- Sampling 延迟降低约 **56.7%**；
- End-to-end 延迟降低约 **57.5%**；
- End-to-end 有效吞吐约 **2.35×**。

### 1024 × 576

| 路径 | Sampling speed |
|---|---:|
| 单 K100AI | ~69.63 s/step |
| **双 K100AI QKV + Attention** | **~21.27 s/step** |

高分辨率下双卡路径约 **3.27×** 更快，因为长序列全局 Attention 的占比更高。

完整数据见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

---

## 3. 正确性 / 画质验证

最终 Standard 路径不是只按“看起来差不多”验收。

同 seed 控制测试中，单卡与双卡路径得到相同媒体内容：

```text
Decoded RGB SHA256
 db47de6f816e90138b77ea2afc6587101e59beac9db85a298c95a32454e729b2

H.264 packet SHA256
 fe430b871f1fee053029e5305ef2794b651e8c948ac84e860b6dc48d6b731b01
```

相关音频控制测试中，PCM / AAC packet 也保持一致。

因此最终保留的优化目标是：

> **Standard H3 的输出行为保持不变，只减少底层计算和跨卡传输开销。**

实验性的 4-step Turbo LoRA 确实更快，但同提示词、同 seed 下会持续改变色彩和质感：更暖、更黄、更高饱和、更暗、更锐。因此它没有进入本仓库的推荐最终路径。详细记录见 [`docs/OPTIMIZATION_HISTORY.md`](docs/OPTIMIZATION_HISTORY.md)。

---

## 4. 模型与运行环境

### 4.1 K100AI

本项目只验证：

```text
Hygon K100AI / gfx928
```

**不要把这里的 kernel 参数、P2P 结果和性能数字直接套用到 K100。**

双卡最终路径要求两张 K100AI 之间具备可用 P2P。

### 4.2 H3 INT8 ConvRot 模型

本次实际使用的 INT8 ConvRot 主模型与 Qwen3-VL 文本编码器来自 ModelScope：

**`Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot`**

<https://www.modelscope.cn/models/Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot>

使用的文件：

```text
MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
```

模型权重不由本仓库重新分发。

MiniMax H3 官方上游：

<https://huggingface.co/MiniMaxAI/MiniMax-H3>

### 4.3 VAE

使用 ComfyUI / MiniMax H3 工作流对应的视频和音频 VAE：

```text
minimax_h3_video_vae_fp16.safetensors
minimax_h3_audio_vae_fp32.safetensors
```

### 4.4 测试运行时

```text
GPU:     Hygon K100AI / gfx928
OS:      Ubuntu 22.04 container
DTK:     26.04 family
Torch:   2.10.0
Triton:  3.5.0
HIP:     6.3.26093
ComfyUI: bdcb886a4705a03cf40f4a7226de9fc7c059fc90
```

使用过的 SourceFind 基础镜像：

```text
harbor.sourcefind.cn:5443/dcu/admin/base/custom:vllm018-ubuntu22.04-dtk26.04-qwen3.6-20260423
```

它只作为可复现的 DTK/Torch 基础环境，不是 H3 专用镜像。

ComfyUI：<https://github.com/Comfy-Org/ComfyUI>

---

## 5. 复现

完整说明见 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)。下面是最短可复现路径。

### 5.1 克隆本仓库并准备目录

```bash
export H3_ROOT=/opt/minimax-h3-k100ai
mkdir -p "$H3_ROOT"

# clone this repository wherever you prefer
# then:
export H3_REPO=/path/to/minimax-h3-k100ai-optimization
```

### 5.2 获取固定版本 ComfyUI

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git "$H3_ROOT/ComfyUI"
git -C "$H3_ROOT/ComfyUI" checkout bdcb886a4705a03cf40f4a7226de9fc7c059fc90

export H3_COMFYUI="$H3_ROOT/ComfyUI"
```

### 5.3 下载实际使用的 INT8 ConvRot 模型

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

把文件放到 ComfyUI 对应模型目录，例如：

```text
ComfyUI/models/diffusion_models/MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors
ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
```

再按官方 MiniMax H3 / ComfyUI 工作流准备视频和音频 VAE。

### 5.4 构建不覆盖 DTK Torch 的依赖层

不要直接用普通 pip 安装覆盖 SourceFind 镜像里的 Torch/Triton。

```bash
bash "$H3_REPO/scripts/build_runtime_overlay.sh" \
  "$H3_ROOT/runtime_overlay"
```

### 5.5 应用 K100AI comfy-kitchen INT8 overlay

最终实验针对 comfy-kitchen 0.2.26-era 的 Triton backend 布局验证。

已验证基础 wheel：

```text
comfy_kitchen-0.2.26-cp310-cp310-linux_x86_64.whl
SHA256: 17acdf68f4bae2e077621ae3c220c39062d5e4614dc60670eca1db780c11e036
```

从匹配的 `comfy_kitchen` package 创建 overlay：

```bash
python3 "$H3_REPO/scripts/patch_comfy_kitchen_k100ai.py" \
  --source-package /path/to/site-packages/comfy_kitchen \
  --output "$H3_ROOT/pydeps_k100ai"
```

该步骤加入：

- gfx928 INT8 Triton 兼容修复；
- exact row-wise dynamic quantization；
- shape-aware W8A8 GEMM；
- exact BF16 SwiGLU。

### 5.6 应用双 K100AI H3 patch

```bash
python3 "$H3_REPO/scripts/patch_h3_dual_gpu_attention.py" \
  --model-py "$H3_COMFYUI/comfy/ldm/minimax/model.py"

python3 "$H3_REPO/scripts/patch_h3_dual_gpu_qkv.py" \
  --model-py "$H3_COMFYUI/comfy/ldm/minimax/model.py"
```

脚本会在修改目标文件前创建备份。

### 5.7 检查双卡拓扑

```bash
HIP_VISIBLE_DEVICES=0,1 \
PYTHONPATH="$H3_ROOT/pydeps_k100ai:$H3_ROOT/runtime_overlay" \
python3 "$H3_REPO/scripts/benchmark_dual_gpu_attention.py"
```

至少确认：

```text
torch.cuda.device_count() >= 2
P2P 0 -> 1 = true
P2P 1 -> 0 = true
```

### 5.8 启动

```bash
export H3_ROOT=/opt/minimax-h3-k100ai
export H3_COMFYUI="$H3_ROOT/ComfyUI"
export H3_VISIBLE_DEVICES=0,1
export H3_MAIN_DEVICE=0
export H3_REMOTE_DEVICE=1
export H3_PORT=18192

bash "$H3_REPO/scripts/start_h3_k100ai.sh"
```

launcher 会启用：

```text
H3_DUAL_GPU_ATTENTION=1
H3_DUAL_GPU_QKV=1
```

### 5.9 End-to-end smoke / benchmark

服务 ready 后：

```bash
python3 "$H3_REPO/scripts/benchmark_h3_end_to_end.py" \
  --url http://127.0.0.1:18192 \
  --width 768 \
  --height 432 \
  --frames 124 \
  --steps 20 \
  --tile-size 256
```

推荐 Standard 参数：

```text
sampler:   res_multistep
scheduler: simple
VAE tile:  <=256
12 steps:  日常质量/速度
20 steps:  质量与公开 benchmark
```

---

## 6. 仓库结构

```text
patches/        comfy-kitchen 基础 patch
scripts/        overlay、patch、启动、benchmark、媒体对比
runtime_stubs/  不覆盖 DTK Torch 的最小 torchaudio import stub
docs/           完整 benchmark、优化历史、复现和验证记录
```

关键文件：

```text
scripts/patch_comfy_kitchen_k100ai.py
scripts/patch_h3_dual_gpu_attention.py
scripts/patch_h3_dual_gpu_qkv.py
scripts/start_h3_k100ai.sh
scripts/benchmark_h3_end_to_end.py
scripts/compare_media_outputs.py
```

---

## 7. 限制

- 只在 **K100AI / gfx928** 上验证；不代表 K100。
- 双卡加速依赖 P2P 和设备拓扑。
- comfy-kitchen 版本/源码布局变化时可能需要重新移植 patch。
- 不要把 `tile_size` 提高到 768/full-frame 并假设画质不变。
- 4-step Turbo LoRA 不属于最终推荐路径。
- 本仓库不分发 MiniMax H3、Qwen3-VL、VAE、DTK、ComfyUI 或 comfy-kitchen 二进制。

## 8. License

独立原创文档、基准报告等可重新许可的内容采用 [MITNC-1.0](LICENSE)。优化/patch 代码继续采用 GPL-3.0，第三方组件保留各自许可；见 [LICENSE_SCOPE.md](LICENSE_SCOPE.md) 和 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

---

<a id="english"></a>

# English

## 1. Optimizations retained in the final path

The recommended path preserves **Standard MiniMax H3** sampling behavior. The final retained optimizations are:

1. **gfx928 Triton INT8 compatibility** for the K100AI DTK runtime.
2. **Numerically ordered W8A8 dynamic quantization**: Triton BF16 row-absmax plus the original FP32 scaling order.
3. **Shape-aware W8A8 GEMM dispatch** tuned for real H3 packed-sequence shapes rather than generic small-M benchmarks.
4. **Exact BF16 Triton SwiGLU** with PyTorch-compatible truncation order.
5. **Dual-K100AI Attention head parallelism**: 56 heads split 28 + 28.
6. **Dual-K100AI QKV + Attention parallelism** with pre-sharded INT8 QKV weights cached on both accelerators.
7. **VAE safety guard** keeping H3 spatial `tile_size <= 256`.

## 2. Performance

### 768 × 432, 124 frames, 24 fps, 20 steps

| Path | Sampling | Avg. step | End-to-end |
|---|---:|---:|---:|
| Initial working H3 | ~385.6 s | ~19.28 s/step | ~423 s |
| Single-K100AI kernel optimized | ~346.6 s | ~17.33 s/step | ~402.5 s |
| **Dual-K100AI QKV + Attention** | **~166.8 s** | **~8.34 s/step** | **~179.7 s** |

Relative to the initial working baseline:

- sampling latency: **-56.7%**;
- end-to-end latency: **-57.5%**;
- effective end-to-end throughput: **~2.35×**.

### 1024 × 576

| Path | Sampling speed |
|---|---:|
| Single-K100AI | ~69.63 s/step |
| **Dual-K100AI QKV + Attention** | **~21.27 s/step** |

The dual path is about **3.27× faster** at this resolution.

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the complete results.

## 3. Correctness / quality

The final Standard path was accepted only after same-seed media comparisons.

```text
Decoded RGB SHA256
 db47de6f816e90138b77ea2afc6587101e59beac9db85a298c95a32454e729b2

H.264 packet SHA256
 fe430b871f1fee053029e5305ef2794b651e8c948ac84e860b6dc48d6b731b01
```

Controlled audio tests also matched at PCM / AAC packet level where applicable.

The goal is therefore:

> **preserve Standard H3 output behavior while reducing kernel and cross-device overhead.**

A 4-step Turbo LoRA path was tested and was substantially faster, but it consistently changed color/texture distribution. It is documented as a rejected experiment, not the recommended production path.

## 4. Model and runtime

### Hardware

```text
Hygon K100AI / gfx928
```

**K100AI is not K100.** All tuning and performance claims in this repository refer to K100AI only.

### INT8 ConvRot checkpoint

The tested main checkpoint and Qwen3-VL text encoder came from ModelScope:

**`Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot`**

<https://www.modelscope.cn/models/Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot>

Files:

```text
MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
```

Official MiniMax H3 upstream:

<https://huggingface.co/MiniMaxAI/MiniMax-H3>

### Runtime

```text
GPU:     Hygon K100AI / gfx928
OS:      Ubuntu 22.04 container
DTK:     26.04 family
Torch:   2.10.0
Triton:  3.5.0
HIP:     6.3.26093
ComfyUI: bdcb886a4705a03cf40f4a7226de9fc7c059fc90
```

Tested SourceFind base image:

```text
harbor.sourcefind.cn:5443/dcu/admin/base/custom:vllm018-ubuntu22.04-dtk26.04-qwen3.6-20260423
```

## 5. Reproduce

Full details: [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

### ComfyUI

```bash
export H3_ROOT=/opt/minimax-h3-k100ai
export H3_REPO=/path/to/minimax-h3-k100ai-optimization

git clone https://github.com/Comfy-Org/ComfyUI.git "$H3_ROOT/ComfyUI"
git -C "$H3_ROOT/ComfyUI" checkout bdcb886a4705a03cf40f4a7226de9fc7c059fc90
export H3_COMFYUI="$H3_ROOT/ComfyUI"
```

### Download the tested INT8 ConvRot weights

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

Place the files into the corresponding ComfyUI model directories and provide the MiniMax H3 video/audio VAE assets required by the official workflow.

### Build the runtime overlay

```bash
bash "$H3_REPO/scripts/build_runtime_overlay.sh" \
  "$H3_ROOT/runtime_overlay"
```

### Apply the K100AI comfy-kitchen overlay

Validated base layout:

```text
comfy_kitchen-0.2.26-cp310-cp310-linux_x86_64.whl
SHA256: 17acdf68f4bae2e077621ae3c220c39062d5e4614dc60670eca1db780c11e036
```

```bash
python3 "$H3_REPO/scripts/patch_comfy_kitchen_k100ai.py" \
  --source-package /path/to/site-packages/comfy_kitchen \
  --output "$H3_ROOT/pydeps_k100ai"
```

### Apply dual-K100AI patches

```bash
python3 "$H3_REPO/scripts/patch_h3_dual_gpu_attention.py" \
  --model-py "$H3_COMFYUI/comfy/ldm/minimax/model.py"

python3 "$H3_REPO/scripts/patch_h3_dual_gpu_qkv.py" \
  --model-py "$H3_COMFYUI/comfy/ldm/minimax/model.py"
```

### Check P2P

```bash
HIP_VISIBLE_DEVICES=0,1 \
PYTHONPATH="$H3_ROOT/pydeps_k100ai:$H3_ROOT/runtime_overlay" \
python3 "$H3_REPO/scripts/benchmark_dual_gpu_attention.py"
```

### Start H3

```bash
export H3_VISIBLE_DEVICES=0,1
export H3_PORT=18192

bash "$H3_REPO/scripts/start_h3_k100ai.sh"
```

### End-to-end benchmark

```bash
python3 "$H3_REPO/scripts/benchmark_h3_end_to_end.py" \
  --url http://127.0.0.1:18192 \
  --width 768 \
  --height 432 \
  --frames 124 \
  --steps 20 \
  --tile-size 256
```

Recommended Standard settings:

```text
sampler:   res_multistep
scheduler: simple
VAE tile:  <=256
12 steps:  normal production
20 steps:  quality / published benchmark
```

## 6. Repository layout

```text
patches/        comfy-kitchen base patch
scripts/        overlay, patch, launcher, benchmarks, media comparison
runtime_stubs/  minimal torchaudio import stub that does not replace DTK Torch
docs/           full benchmark history, optimization history, reproduction and validation
```

## 7. Limitations

- Validated on **K100AI / gfx928 only**.
- Dual-GPU acceleration requires usable P2P and favorable topology.
- A different comfy-kitchen version/layout may require porting the patch.
- Do not increase H3 VAE spatial tile size above 256 without independent artifact validation.
- The 4-step Turbo LoRA experiment is not the recommended final path.
- Model weights, ComfyUI, comfy-kitchen binaries, DTK and the SourceFind image are not redistributed.

## 8. License

Eligible independently authored documentation and benchmark reports are licensed under [MITNC-1.0](LICENSE). Optimization/patch code remains GPL-3.0. Third-party components retain their own terms; see [LICENSE_SCOPE.md](LICENSE_SCOPE.md) and [`THIRD_PARTY.md`](THIRD_PARTY.md).
