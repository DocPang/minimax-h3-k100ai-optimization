# Optimization history

This document records the optimization path from the first working MiniMax H3 deployment to the final recommended K100AI path.

All hardware references in this document mean **Hygon K100AI / gfx928**. K100AI and K100 are different products.

## Stage 0 — Initial working H3

The first goal was simply to get the native MiniMax H3 FL2VA workflow running correctly on K100AI with the pruned INT8 ConvRot model and Qwen3-VL text encoder.

Representative baseline used later for comparison:

```text
768 × 432
124 frames
24 fps
20 Standard H3 steps
~19.28 s/step
~423 s end-to-end
```

At this stage the stack was functional but used generic/fallback paths for several gfx928 operations.

## Stage 1 — Make the Triton INT8 path compile on gfx928

The installed Triton/DTK combination did not provide the exact `libdevice.rint` symbol expected by the original path. Replacing it with `libdevice.nearbyint` allowed the INT8 row-quantization kernel to compile.

This was only a compatibility step. It was not accepted as a final optimization by itself.

## Stage 2 — Fast fused INT8 prototype

A fused Triton `INT8 linear` prototype showed large isolated GEMM speedups. Early results looked very promising:

- representative large linears improved by roughly 2×–4×;
- 608-class end-to-end sampling dropped sharply.

However, the fused kernel changed floating-point scale/writeback order. The per-layer numerical difference was tiny, but diffusion amplified it over many blocks and sampling steps. Controlled same-seed videos visibly diverged and quality degraded.

**Decision:** reject any optimization that changes the Standard H3 trajectory unless explicitly marked approximate/experimental.

## Stage 3 — Exact INT8 GEMM + original scale order

The next design kept integer GEMM acceleration while restoring the trusted operation order:

```text
row quantization compatible with eager
INT8 x INT8 -> INT32
original FP32 scale multiplication
BF16 output
```

The INT32 accumulator was checked against `torch._int_mm`.

This recovered correctness but provided only a moderate end-to-end speedup.

## Stage 4 — K100AI-tuned BK64 and real-shape benchmarking

Synthetic `M=256/1024` microbenchmarks were misleading for H3. Runtime instrumentation showed real packed sequence sizes around:

```text
M≈8175   for 608 × 352 / 124-frame tests
M≈12500  for 768 × 432 / 124-frame tests
```

Re-running tuning on the actual H3 shapes found better K100AI configurations, including larger K blocks than the upstream autotuner selected.

This also exposed a key rule that remains in the final code:

> Tune and dispatch by real `(M,K,N)` shape. A configuration that wins at one H3 resolution may lose at another.

## Stage 5 — AITER-style gfx928 W8A8 dispatch

The language-model optimization work on the same K100AI platform showed that AITER-style XCD-aware scheduling could substantially improve real W8A8 GEMMs.

That scheduling idea was adapted to H3 and tested on all four major linear shapes.

The final dispatch policy only uses specialized configurations where they win. Unsupported or negative-return shapes fall back to the exact path.

## Stage 6 — Bit-exact Triton row quantization

The original eager row quantizer repeatedly scans very large BF16 activation matrices.

A fully fused Triton version was fast but differed by 1 ULP in some FP32 scales because the compiler could replace division with reciprocal multiplication.

The retained two-stage design is:

```text
Triton: BF16 row absmax
PyTorch: exact FP32 max / 127 order
Triton: quantize with the exact scale
```

This made both `qdata` and `scale` elementwise equal to the reference while accelerating the expensive memory scans by about 4.4×–5.5× in tested H3 shapes.

## Stage 7 — Bit-exact Triton SwiGLU

The H3 MLP down path performs SwiGLU before ConvRot/INT8 projection.

A BF16 Triton kernel was written to preserve PyTorch BF16 truncation order:

```text
BF16(gate * sigmoid(gate))
-> BF16(silu * up)
```

This produced roughly 2× isolated speedup and elementwise identical output.

## Stage 8 — Attention backend investigation

At higher resolution, INT8 GEMM stopped being the dominant cost. The next target was global attention.

Tested paths:

- PyTorch SDPA / working Cutlass backend;
- explicit `flash_attn` path;
- third-party Triton Flash Attention;
- AOTriton backend selection;
- CK backend selection;
- AITER/CK FMHA wrappers.

Results:

- explicit Flash and PyTorch SDPA resolved to effectively the same working path;
- third-party Triton Flash Attention was about 24% slower and numerically unsafe at the longer sequence length;
- AOTriton was not compiled into the tested Torch build;
- CK SDPA was not available for gfx928 in the tested build;
- the AITER CK wrapper/source package was version-mismatched and not a practical production route.

**Decision:** keep the known-correct PyTorch/Cutlass attention backend.

## Stage 9 — Dual-K100AI attention head parallelism

Because H3 has 56 independent attention heads, the first multi-accelerator design split them 28 + 28.

The two accelerators compute attention in parallel and the remote result is copied back to the main device in original head order.

This was especially effective at longer sequence lengths. At 768 × 432, steady-state sampling fell from about 17.14 s/step to about 12.44 s/step.

## Stage 10 — Dual-K100AI QKV + attention

Attention-only parallelism still transferred full Q/K/V tensors to the remote accelerator.

The larger improvement came from splitting the quantized QKV projection itself:

1. identify the checkpoint row layout `[Q heads | K heads | V heads]`;
2. split QKV INT8 weight/scales by head range;
3. cache local and remote shards;
4. copy the smaller input activation to the remote K100AI;
5. compute remote QKV, RMS/RoPE and attention there;
6. compute local QKV/RMS/RoPE/attention on the main K100AI;
7. copy remote attention output back and concatenate.

At 768 × 432, this reduced the steady-state step from ~12.44 s to ~8.34 s.

A same-seed single-vs-dual control test produced identical decoded RGB and H.264 packet hashes.

## Stage 11 — VAE decode investigation

VAE decoding appeared to be a large post-sampling bottleneck, so larger spatial tiles were tested.

Increasing H3 VAE tile size to 768 reduced decode time, but created visible 16×16 grid artifacts and temporal instability.

A strict same-latent A/B proved the issue came from decode tiling, not from dual-GPU attention, AITER, Triton GEMM, Torch 2.10, or image-to-video conditioning.

The final production path therefore:

- restores the normal H3 VAE source;
- clamps H3 spatial tile size to 256;
- does not use the experimental full-frame decode path.

Earlier temporal-pulse patches were superseded by this control-variable result and are not part of the final recommended release.

## Stage 12 — Torch compile / graph experiments

### Inductor

```text
no compile warm: ~5.17 s/step
first Inductor run: ~73–74 s/step including compilation
warm Inductor: ~5.25 s/step
```

The model also contains Tensor->Python scalar conversions that cause graph breaks.

**Decision:** reject.

### CUDAGraphs

The quantized custom-op FakeTensor metadata was incompatible with the graph backend.

**Decision:** reject.

## Stage 13 — Dynamic VRAM / HighVRAM

Forcing the full model to remain resident and disabling dynamic/async offload changed end-to-end time by only about 0.4% in the tested setup.

Transfers observed by the profiler were highly overlapped with computation.

**Decision:** keep normal dynamic behavior.

## Stage 14 — Turbo 4-step experiment

A later experiment evaluated the official/newer H3 Turbo 4-step LoRA path.

The speed result was real:

```text
608 × 352, ~5.17 s clip
Standard 12-step end-to-end: ~88.8 s
Turbo 4-step warmed:        ~37.7 s
```

But controlled same-prompt/same-seed analysis showed a persistent style shift:

- higher red/blue ratio;
- much warmer highlights;
- slightly higher saturation;
- darker average luminance;
- stronger local edge/texture energy.

Subjectively this looked yellower, heavier and more over-sharpened than Standard H3. Lowering LoRA strength did not reliably restore Standard color.

**Decision:** do not use Turbo as the final/default path. Standard 12-step generation remains the recommended production behavior.

## Final retained stack

The final recommended K100AI path consists of:

- Torch 2.10 / Triton 3.5 / DTK 26.04 runtime;
- K100AI-compatible Triton rounding fix;
- exact two-stage BF16 row quantization;
- selective AITER-style W8A8 GEMM;
- exact BF16 SwiGLU;
- dual-K100AI attention;
- dual-K100AI QKV + attention;
- dynamic fallbacks;
- H3 VAE spatial tile <=256;
- Standard H3 sampler/step behavior.
