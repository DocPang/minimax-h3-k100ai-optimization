# Public release validation status

All hardware-specific validation in this project refers to **Hygon K100AI / gfx928**. K100AI and K100 are different products.

## Validated in the production K100AI environment

The retained optimization path was developed and benchmarked on K100AI hardware with:

```text
Torch 2.10.0
Triton 3.5.0
HIP 6.3.26093
DTK 26.04 family
```

The final dual-K100AI QKV + Attention path was exercised in real H3 generation workloads, including same-seed media comparisons documented in `BENCHMARKS.md`.

The environment checker was executed in the running K100AI container and detected:

```text
2 visible devices
name: K100_AI
arch: gfx928:sramecc+:xnack-
63.98 GiB each
P2P 0->1: true
P2P 1->0: true
```

## Public comfy-kitchen patch validation

`patches/comfy_kitchen_0.2.26_k100ai.patch` was applied from scratch to the unpacked K100AI/gfx928 comfy-kitchen 0.2.26 package used by the experiments.

The resulting `quantization.py`:

- applied without manual edits;
- passed Python compilation;
- contained the expected exact-quantization, K100AI GEMM-dispatch and input-activation markers.

The exact base wheel used during development is identified in `REPRODUCTION.md` by filename and SHA-256, but is not redistributed.

## Public ComfyUI patch validation

A clean official ComfyUI checkout at:

```text
bdcb886a4705a03cf40f4a7226de9fc7c059fc90
```

was used for public patch validation.

The release scripts were applied in order:

```text
patch_h3_dual_gpu_attention.py
patch_h3_dual_gpu_qkv.py
```

The patched official `comfy/ldm/minimax/model.py` passed Python compilation.

This public path does not depend on the older locally backported ComfyUI tree used during early development.

## Runtime-overlay validation

The tested SourceFind DTK image already provides the K100AI Torch/Triton stack and core ML dependencies. The release runtime-overlay builder therefore uses `pip --no-deps` and installs only the additional pinned packages required by the official ComfyUI H3 target commit.

The generated overlay was checked to ensure it does not install top-level:

```text
torch
torchvision
triton
nvidia-*
cuda-*
```

The official ComfyUI H3 checkout was then started from this clean release layout with one K100AI visible for DTK/Triton initialization and ComfyUI itself forced to CPU mode. The server started and the API returned a registered:

```text
MiniMaxH3ImageToVideo
```

node.

The minimal torchaudio stub included in this repository is import-only. It is sufficient for the validated Standard H3 native generation/decode path but is not a replacement for real torchaudio when external-audio resampling or other torchaudio-dependent nodes are required.

## Validation boundary

At the time this public package was assembled, all physical K100AI devices on the shared test server were occupied by long-running production/model services. We therefore did **not** interrupt those workloads to repeat a full end-to-end H3 generation from the brand-new clean official-ComfyUI checkout.

The following are already independently validated:

1. the production optimized H3 execution path on K100AI;
2. the public comfy-kitchen patch from its documented base package;
3. the public dual-H3 patches against the official ComfyUI H3 commit;
4. the clean runtime overlay and official H3 node registration;
5. same-seed single/dual media correctness in the production-compatible tree.

A clean-checkout end-to-end smoke generation should still be run before claiming a byte-for-byte independent reproduction on another machine. Use `scripts/benchmark_h3_end_to_end.py` after installing the documented model assets.
