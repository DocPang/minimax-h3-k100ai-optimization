# Third-party components and attribution

This repository contains optimization/patch scripts and benchmark documentation. It does **not** redistribute MiniMax H3 model weights, Qwen3-VL text-encoder weights, ComfyUI itself, comfy-kitchen binaries, DTK binaries, or the SourceFind container image.

## MiniMax H3

Official upstream model repository:

https://huggingface.co/MiniMaxAI/MiniMax-H3

The INT8 ConvRot checkpoint and Qwen3-VL text encoder used by the published K100AI benchmarks were downloaded from:

https://www.modelscope.cn/models/Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot

Model weights and associated assets are not redistributed here and remain subject to the terms published by their respective upstream distributors. The repository licenses described in LICENSE_SCOPE.md do not replace or override those terms.

## ComfyUI

Upstream:

https://github.com/Comfy-Org/ComfyUI

ComfyUI is distributed under GPL-3.0. The dual-K100AI patch scripts in this repository target ComfyUI's native MiniMax H3 implementation and should be used with a compatible ComfyUI checkout.

## comfy-kitchen

Project page:

https://pypi.org/project/comfy-kitchen/

comfy-kitchen is published under Apache-2.0. The unified patch in this repository modifies the Triton INT8 quantization/linear backend used by the tested H3 INT8 ConvRot path.

The public patch was validated against the comfy-kitchen 0.2.26-era layout used during the K100AI experiments. Newer releases may require patch adjustments.

## AITER

Upstream:

https://github.com/ROCm/aiter

AITER is MIT licensed. The K100AI W8A8 kernel in this repository uses an AITER-style XCD-aware scheduling strategy adapted and independently tested for H3/gfx928 shapes. It is not a claim of official AITER support for K100AI/gfx928.

## SourceFind / DTK runtime

Runtime reference used during development:

https://developer.sourcefind.cn/codes/modelzoo/qwen3.6

Tested image identifier:

```text
harbor.sourcefind.cn:5443/dcu/admin/base/custom:vllm018-ubuntu22.04-dtk26.04-qwen3.6-20260423
```

DTK/HyHAL/container binaries are not redistributed by this repository and remain subject to their respective terms.

## Hardware naming

All accelerator-specific changes in this repository target **Hygon K100AI / gfx928**.

**K100AI and K100 are different products.** No benchmark or tuning claim in this repository should be attributed to K100.
