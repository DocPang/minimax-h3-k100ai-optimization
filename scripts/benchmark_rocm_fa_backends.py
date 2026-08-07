import gc
import json
import statistics
import time
import traceback

import torch
import torch.nn.functional as F


def timed(fn, warmup=2, reps=5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(reps):
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "times_ms": values,
    }, out


def compare(out, ref):
    if torch.equal(out, ref):
        return {"equal": True, "diff_count": 0, "max_abs": 0.0, "mae": 0.0}
    diff = (out.float() - ref.float()).abs()
    return {
        "equal": False,
        "diff_count": int((out != ref).sum()),
        "max_abs": float(diff.max()),
        "mae": float(diff.mean()),
        "relative_l2": float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref.float()).clamp_min(1e-12)),
    }


torch.manual_seed(20260805)
result = {
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "device": torch.cuda.get_device_name(0),
    "initial_backend": str(torch.backends.cuda.preferred_rocm_fa_library()),
    "runs": [],
}

for seq in (8175, 12500):
    q = torch.randn((1, 56, seq, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    rec = {"shape": [1, 56, seq, 128], "backends": {}}
    refs = {}
    for backend in ("default", "cutlass", "aotriton", "ck"):
        try:
            selected = torch.backends.cuda.preferred_rocm_fa_library(backend)
            stats, out = timed(
                lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False),
                warmup=2,
                reps=5,
            )
            rec["backends"][backend] = {"selected": str(selected), **stats}
            refs[backend] = out.detach().clone()
        except Exception as exc:
            rec["backends"][backend] = {
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    ref_name = "cutlass" if "cutlass" in refs else next(iter(refs))
    rec["reference"] = ref_name
    for backend, out in refs.items():
        rec["backends"][backend]["vs_reference"] = compare(out, refs[ref_name])
    result["runs"].append(rec)
    del q, k, v, refs
    gc.collect()
    torch.cuda.empty_cache()

# Restore default for any caller sharing the process.
torch.backends.cuda.preferred_rocm_fa_library("default")
print(json.dumps(result, indent=2))
