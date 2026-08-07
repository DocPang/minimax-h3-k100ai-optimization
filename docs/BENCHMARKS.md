# Benchmarks

All results in this document are for **Hygon K100AI / gfx928**. K100AI and K100 are different products.

Unless noted otherwise, H3 uses the FL2VA pruned INT8 ConvRot model and Standard H3 sampling.

## 1. Baseline and final result

### 768 × 432, 124 frames, 24 fps, 20 steps

| Stage | Avg. sampling step | Sampling total | End-to-end |
|---|---:|---:|---:|
| Initial working H3 baseline | ~19.28 s | ~385.6 s | ~423 s |
| Single-K100AI optimized kernels | ~17.33 s | ~346.6 s | ~402.45 s |
| Dual-K100AI QKV + Attention | **~8.34 s** | **~166.8 s** | **~179.72 s** |

Initial -> final:

- sampling speedup: about **2.31×**;
- end-to-end speedup: about **2.35×**;
- end-to-end wall time: about **7:03 -> 2:59.7**.

## 2. Single-K100AI kernel optimization

### 608 × 352

| Path | Steady-state step time |
|---|---:|
| Exact reference | 6.42 s/step |
| Selective AITER-style W8A8 | 5.75 s/step |
| + exact Triton row quantization | 5.37 s/step |
| + exact Triton SwiGLU | 5.32 s/step |
| fully warmed complete workflow | **5.18 s/step** |

Fully warmed gain vs exact reference: about **19.3%**.

### 768 × 432

| Path | Steady-state step time |
|---|---:|
| Exact reference | 18.38 s/step |
| selective AITER-style QKV | 17.81 s/step |
| + exact Triton row quantization | 17.24 s/step |
| + exact Triton SwiGLU | **17.14 s/step** |

Gain vs exact reference: about **6.7%**.

The smaller gain at 768 × 432 is expected: global attention takes a much larger share of total runtime as sequence length grows.

## 3. Major H3 linear layers

### Packed M ≈ 8175

| Linear | Optimized | Reference | Speedup | Numerical result |
|---|---:|---:|---:|---|
| QKV 5376 -> 21504 | 14.90 ms | 31.64 ms | 2.12× | exact |
| MLP up 5376 -> 28672 | 31.89 ms | 41.65 ms | 1.31× | exact |
| Attention out 7168 -> 5376 | 8.05 ms | 12.43 ms | 1.54× | exact |
| SwiGLU + MLP down | 18.35 ms | 31.62 ms | 1.72× | exact |

### Packed M ≈ 12500

| Linear | Optimized | Reference | Speedup | Numerical result |
|---|---:|---:|---:|---|
| QKV 5376 -> 21504 | 29.07 ms | 46.75 ms | 1.61× | exact |
| MLP up 5376 -> 28672 | 52.21 ms | 61.88 ms | 1.19× | exact |
| Attention out 7168 -> 5376 | 16.39 ms | 18.18 ms | 1.11× | exact |
| SwiGLU + MLP down | 33.63 ms | 42.52 ms | 1.26× | exact |

At M≈12500 only QKV uses the AITER-style specialized kernel in the retained dispatch policy. The other linears use the exact fallback because their specialized configurations no longer win enough to justify dispatch.

## 4. Exact row-wise BF16 -> INT8 quantization

| Shape | Eager | Exact Triton | Speedup |
|---|---:|---:|---:|
| 8175 × 5376 | 2.414 ms | 0.441 ms | 5.47× |
| 8175 × 14336 | 4.371 ms | 0.987 ms | 4.43× |
| 12500 × 5376 | 2.728 ms | 0.603 ms | 4.53× |
| 12500 × 14336 | 6.570 ms | 1.451 ms | 4.53× |

For all four shapes:

```text
INT8 qdata: elementwise equal
FP32 scale: elementwise equal
```

## 5. Exact SwiGLU

| Shape | PyTorch | Triton | Speedup |
|---|---:|---:|---:|
| 8175 × 28672 | 2.332 ms | 1.137 ms | 2.05× |
| 12500 × 28672 | 3.520 ms | 1.686 ms | 2.09× |

The retained implementation follows the same BF16 truncation order as the reference path.

## 6. Dual-K100AI attention

The first multi-accelerator experiment split 56 H3 attention heads into 28 + 28.

Representative 768-class H3 sampling:

```text
single-K100AI optimized: ~17.14 s/step
dual attention only:     ~12.44 s/step
dual QKV + attention:     ~8.34 s/step
```

The QKV split is the larger gain because the remote device receives the input activation and computes its own Q/K/V rather than receiving three already-expanded Q/K/V tensors.

## 7. Higher resolution

### 1024 × 576

| Path | Sampling |
|---|---:|
| Single-K100AI | ~69.63 s/step |
| Dual-K100AI QKV + Attention | **~21.27 s/step** |

Speedup: about **3.27×**.

### 1280 × 720 probe

Dual-K100AI QKV + Attention successfully ran without OOM in the tested probe, but cost rose to about **78.2 s/step**. This resolution is dominated by long-sequence attention and is not recommended as the default production setting.

## 8. Single vs dual correctness control

124 frames, 512 × 768, same seed, same latent-generation settings, safe VAE tile 256:

```text
optimized single decoded RGB SHA256:
db47de6f816e90138b77ea2afc6587101e59beac9db85a298c95a32454e729b2

optimized dual decoded RGB SHA256:
db47de6f816e90138b77ea2afc6587101e59beac9db85a298c95a32454e729b2

H.264 packet SHA256 for both:
fe430b871f1fee053029e5305ef2794b651e8c948ac84e860b6dc48d6b731b01
```

## 9. VAE tile control

Same latent, only spatial VAE tile changed:

| Tile | Vertical 16px grid | Horizontal 16px grid | 17-frame boundary jump |
|---|---:|---:|---:|
| 768 | 2.8035× | 2.4148× | 17.7791 |
| 256 | 1.6520× | 1.2472× | 2.2156 |

The final production recommendation is `tile_size <= 256`.

## 10. Rejected Turbo experiment

A later 4-step Turbo LoRA path was evaluated because it reduced a warmed 5-second 608 × 352 job from ~88.8 s to ~37.7 s end-to-end. It was not retained because controlled color/texture comparisons showed a persistent style shift relative to Standard H3:

- warmer/yellower highlights;
- higher saturation;
- darker midtones;
- stronger local edge/texture energy.

The repository therefore reports Turbo as an experiment, not as the recommended final path.
