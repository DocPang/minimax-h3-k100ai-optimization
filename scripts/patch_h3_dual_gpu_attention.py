#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-py", required=True, help="Path to ComfyUI comfy/ldm/minimax/model.py")
    args = parser.parse_args()

    p = Path(args.model_py).resolve()
    if not p.is_file():
        raise SystemExit(f"model.py not found: {p}")
    backup = p.with_suffix(".py.pre_dual_k100ai_attention")
    text = p.read_text()
    if not backup.exists():
        shutil.copy2(p, backup)

    if "import os\n" not in text:
        text = text.replace("import math\n", "import math\nimport os\n", 1)

    # K100AI/ROCm compatibility: the tested eager backend rejects the in-place
    # RMS+RoPE helper for tensors tracked by autograd. Use the functionally
    # equivalent out-of-place helper for both training and inference.
    rope_old = '''            if comfy.model_management.in_training:\n                q, k = comfy.quant_ops.ck.rms_rope_split_half(\n                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)\n            else:\n                comfy.quant_ops.ck.rms_rope_split_half_(\n                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)\n'''
    rope_new = '''            q, k = comfy.quant_ops.ck.rms_rope_split_half(\n                q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)\n'''
    if rope_old in text:
        text = text.replace(rope_old, rope_new, 1)

    marker = "\nclass Attention(nn.Module):\n"
    helper = r'''

_H3_DUAL_GPU_ATTENTION = os.environ.get("H3_DUAL_GPU_ATTENTION", "0") == "1"
_H3_DUAL_GPU_ATTN_MIN_SEQ = int(os.environ.get("H3_DUAL_GPU_ATTN_MIN_SEQ", "10000"))
_H3_DUAL_GPU_ATTN_REMOTE = int(os.environ.get("H3_DUAL_GPU_ATTN_REMOTE", "1"))
_H3_DUAL_GPU_ATTN_SCRATCH = {}


def _h3_dual_gpu_attention(q, k, v):
    """Split H3 attention heads over two K100AI accelerators.

    Attention heads are independent, so no cross-device reduction is required.
    The remote result is copied back and concatenated in the original head order.
    The function returns None whenever topology, memory or shape checks fail.
    """
    if (not _H3_DUAL_GPU_ATTENTION or q.shape[2] < _H3_DUAL_GPU_ATTN_MIN_SEQ
            or torch.cuda.device_count() <= _H3_DUAL_GPU_ATTN_REMOTE
            or q.device.type != "cuda" or q.shape[1] < 2):
        return None

    local = q.device.index if q.device.index is not None else torch.cuda.current_device()
    remote = _H3_DUAL_GPU_ATTN_REMOTE
    if remote == local:
        return None
    try:
        if not torch.cuda.can_device_access_peer(local, remote):
            return None
        free_remote, _ = torch.cuda.mem_get_info(remote)
        half_heads = q.shape[1] // 2
        half_bytes = q.shape[0] * half_heads * q.shape[2] * q.shape[3] * q.element_size()
        if free_remote < half_bytes * 5 + 512 * 1024 * 1024:
            return None

        key = (local, remote, tuple(q.shape), q.dtype)
        scratch = _H3_DUAL_GPU_ATTN_SCRATCH.get(key)
        remote_shape = (q.shape[0], half_heads, q.shape[2], q.shape[3])
        if scratch is None:
            with torch.cuda.device(remote):
                scratch = {
                    "q": torch.empty(remote_shape, dtype=q.dtype, device=f"cuda:{remote}"),
                    "k": torch.empty(remote_shape, dtype=k.dtype, device=f"cuda:{remote}"),
                    "v": torch.empty(remote_shape, dtype=v.dtype, device=f"cuda:{remote}"),
                    "stream": torch.cuda.Stream(device=remote),
                }
            _H3_DUAL_GPU_ATTN_SCRATCH[key] = scratch

        local_stream = torch.cuda.current_stream(local)
        local_stream.synchronize()
        with torch.cuda.device(remote), torch.cuda.stream(scratch["stream"]):
            scratch["q"].copy_(q[:, half_heads:], non_blocking=True)
            scratch["k"].copy_(k[:, half_heads:], non_blocking=True)
            scratch["v"].copy_(v[:, half_heads:], non_blocking=True)
            remote_out = torch.nn.functional.scaled_dot_product_attention(
                scratch["q"], scratch["k"], scratch["v"],
                attn_mask=None, dropout_p=0.0, is_causal=False,
            )
        local_out = torch.nn.functional.scaled_dot_product_attention(
            q[:, :half_heads], k[:, :half_heads], v[:, :half_heads],
            attn_mask=None, dropout_p=0.0, is_causal=False,
        )
        scratch["stream"].synchronize()
        remote_back = remote_out.to(q.device, non_blocking=True)
        out = torch.cat((local_out, remote_back), dim=1)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], q.shape[1] * q.shape[3])
    except Exception:
        return None
'''

    if "_h3_dual_gpu_attention" not in text:
        if marker not in text:
            raise SystemExit("Attention class marker not found; unsupported ComfyUI H3 source")
        text = text.replace(marker, helper + marker, 1)

    old = "        out = optimized_attention(q, k, v, self.heads, mask=None, skip_reshape=True, transformer_options=transformer_options)\n"
    new = "        out = _h3_dual_gpu_attention(q, k, v)\n        if out is None:\n            out = optimized_attention(q, k, v, self.heads, mask=None, skip_reshape=True, transformer_options=transformer_options)\n"
    if old in text:
        text = text.replace(old, new, 1)
    elif new not in text:
        raise SystemExit("Attention call site not found; unsupported ComfyUI H3 source")

    p.write_text(text)
    print(f"patched: {p}")
    print(f"backup:  {backup}")


if __name__ == "__main__":
    main()
