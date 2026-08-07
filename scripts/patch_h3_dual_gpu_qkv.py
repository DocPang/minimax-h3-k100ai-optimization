#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model-py", required=True, help="Path to ComfyUI comfy/ldm/minimax/model.py")
args = parser.parse_args()
p = Path(args.model_py).resolve()
if not p.is_file():
    raise SystemExit(f"model.py not found: {p}")
backup = p.with_suffix(".py.pre_dual_k100ai_qkv")
text = p.read_text()
if not backup.exists():
    shutil.copy2(p, backup)

anchor='_H3_DUAL_GPU_ATTN_SCRATCH = {}\n'
insert=r'''
_H3_DUAL_GPU_QKV = os.environ.get("H3_DUAL_GPU_QKV", "0") == "1"
_H3_DUAL_GPU_QKV_SCRATCH = {}
_H3_DUAL_GPU_REMOTE_ROPE = {"source_id": None, "tensor": None}


def _h3_get_dual_qkv_shards(attn, local, remote):
    weight = attn.qkv_proj.weight
    if not hasattr(weight, "_qdata") or not hasattr(weight, "_params"):
        return None
    params = weight._params
    if not getattr(params, "convrot", False):
        return None
    qdata = weight._qdata
    scale = params.scale.reshape(-1)
    inner = attn.heads * attn.head_dim
    half = (attn.heads // 2) * attn.head_dim
    source_key = (qdata.data_ptr(), scale.data_ptr(), local, remote)
    cached = getattr(attn, "_h3_dual_qkv_shards", None)
    if cached is not None and cached["source_key"] == source_key:
        return cached

    # Checkpoint row order is [all Q heads | all K heads | all V heads].
    local_w = torch.cat((qdata[0:half], qdata[inner:inner+half], qdata[2*inner:2*inner+half]), dim=0).contiguous()
    local_s = torch.cat((scale[0:half], scale[inner:inner+half], scale[2*inner:2*inner+half]), dim=0).contiguous()
    remote_w_local = torch.cat((qdata[half:inner], qdata[inner+half:2*inner], qdata[2*inner+half:3*inner]), dim=0).contiguous()
    remote_s_local = torch.cat((scale[half:inner], scale[inner+half:2*inner], scale[2*inner+half:3*inner]), dim=0).contiguous()
    with torch.cuda.device(remote):
        remote_w = remote_w_local.to(device=f"cuda:{remote}", non_blocking=False)
        remote_s = remote_s_local.to(device=f"cuda:{remote}", non_blocking=False)
        qnorm = comfy.model_management.cast_to(attn.q_norm.weight, device=f"cuda:{remote}").contiguous()
        knorm = comfy.model_management.cast_to(attn.k_norm.weight, device=f"cuda:{remote}").contiguous()
    cached = {
        "source_key": source_key,
        "local_w": local_w,
        "local_s": local_s,
        "remote_w": remote_w,
        "remote_s": remote_s,
        "remote_qnorm": qnorm,
        "remote_knorm": knorm,
        "group": getattr(params, "convrot_groupsize", 256),
    }
    attn._h3_dual_qkv_shards = cached
    return cached


def _h3_remote_rope(rope_freqs, remote):
    source_id = id(rope_freqs)
    cached = _H3_DUAL_GPU_REMOTE_ROPE
    if cached["source_id"] != source_id or cached["tensor"] is None:
        cached["source_id"] = source_id
        cached["tensor"] = rope_freqs.to(device=f"cuda:{remote}", non_blocking=False)
    return cached["tensor"]


def _h3_dual_gpu_qkv_attention(attn, x, rope_freqs):
    """Run quantized QKV projection and attention head-parallel over two K100AI accelerators."""
    if (not _H3_DUAL_GPU_QKV or x.shape[0] < _H3_DUAL_GPU_ATTN_MIN_SEQ
            or x.device.type != "cuda" or attn.heads % 2 != 0):
        return None
    local = x.device.index if x.device.index is not None else torch.cuda.current_device()
    remote = _H3_DUAL_GPU_ATTN_REMOTE
    if remote == local or torch.cuda.device_count() <= remote:
        return None
    try:
        if not torch.cuda.can_device_access_peer(local, remote):
            return None
        shards = _h3_get_dual_qkv_shards(attn, local, remote)
        if shards is None:
            return None
        free_remote, _ = torch.cuda.mem_get_info(remote)
        x_bytes = x.numel() * x.element_size()
        if free_remote < x_bytes * 4 + 768 * 1024 * 1024:
            return None

        key=(local, remote, tuple(x.shape), x.dtype)
        scratch=_H3_DUAL_GPU_QKV_SCRATCH.get(key)
        if scratch is None:
            with torch.cuda.device(remote):
                scratch={
                    "x": torch.empty_like(x, device=f"cuda:{remote}"),
                    "stream": torch.cuda.Stream(device=remote),
                }
            _H3_DUAL_GPU_QKV_SCRATCH[key]=scratch

        local_stream=torch.cuda.current_stream(local)
        local_stream.synchronize()
        half_heads=attn.heads//2
        half_inner=half_heads*attn.head_dim
        remote_rope = _h3_remote_rope(rope_freqs, remote) if rope_freqs is not None else None

        with torch.cuda.device(remote), torch.cuda.stream(scratch["stream"]):
            scratch["x"].copy_(x, non_blocking=True)
            yr = comfy.quant_ops.ck.int8_linear(
                scratch["x"], shards["remote_w"], shards["remote_s"],
                bias=None, out_dtype=x.dtype, convrot=True,
                convrot_groupsize=shards["group"],
            )
            qr, kr, vr = yr.split(half_inner, dim=-1)
            vr = vr.view(x.shape[0], half_heads, attn.head_dim)
            if remote_rope is not None:
                qr = qr.view(1, x.shape[0], half_heads, attn.head_dim)
                kr = kr.view(1, x.shape[0], half_heads, attn.head_dim)
                rot = remote_rope.shape[-3] * 2
                qr, kr = comfy.quant_ops.ck.rms_rope_split_half(
                    qr, kr, remote_rope, shards["remote_qnorm"], shards["remote_knorm"],
                    epsilon=attn.q_norm.eps, rot_dim=rot,
                )
                qr, kr = qr[0], kr[0]
            else:
                qr = attn.q_norm(qr.view(x.shape[0], half_heads, attn.head_dim))
                kr = attn.k_norm(kr.view(x.shape[0], half_heads, attn.head_dim))
            remote_out = torch.nn.functional.scaled_dot_product_attention(
                qr.transpose(0,1).unsqueeze(0), kr.transpose(0,1).unsqueeze(0),
                vr.transpose(0,1).unsqueeze(0), attn_mask=None,
                dropout_p=0.0, is_causal=False,
            )

        yl = comfy.quant_ops.ck.int8_linear(
            x, shards["local_w"], shards["local_s"],
            bias=None, out_dtype=x.dtype, convrot=True,
            convrot_groupsize=shards["group"],
        )
        ql, kl, vl = yl.split(half_inner, dim=-1)
        vl = vl.view(x.shape[0], half_heads, attn.head_dim)
        if rope_freqs is not None:
            ql = ql.view(1, x.shape[0], half_heads, attn.head_dim)
            kl = kl.view(1, x.shape[0], half_heads, attn.head_dim)
            qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            ql, kl = comfy.quant_ops.ck.rms_rope_split_half(
                ql, kl, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot,
            )
            ql, kl = ql[0], kl[0]
        else:
            ql = attn.q_norm(ql.view(x.shape[0], half_heads, attn.head_dim))
            kl = attn.k_norm(kl.view(x.shape[0], half_heads, attn.head_dim))
        local_out = torch.nn.functional.scaled_dot_product_attention(
            ql.transpose(0,1).unsqueeze(0), kl.transpose(0,1).unsqueeze(0),
            vl.transpose(0,1).unsqueeze(0), attn_mask=None,
            dropout_p=0.0, is_causal=False,
        )
        scratch["stream"].synchronize()
        remote_back = remote_out.to(x.device, non_blocking=True)
        out = torch.cat((local_out, remote_back), dim=1)
        out = out.transpose(1,2).reshape(1, x.shape[0], attn.heads * attn.head_dim)
        return attn.out_proj(out.squeeze(0))
    except Exception as exc:
        if not getattr(attn, "_h3_dual_qkv_warned", False):
            attn._h3_dual_qkv_warned = True
            print(f"H3 dual-QKV fallback: {type(exc).__name__}: {exc}", flush=True)
        return None
'''
if '_H3_DUAL_GPU_QKV =' not in text:
    if anchor not in text: raise SystemExit('anchor missing')
    text=text.replace(anchor,anchor+insert,1)

old='''    def forward(self, x, rope_freqs=None, transformer_options={}):
        s = x.shape[0]
'''
new='''    def forward(self, x, rope_freqs=None, transformer_options={}):
        dual_qkv_out = _h3_dual_gpu_qkv_attention(self, x, rope_freqs)
        if dual_qkv_out is not None:
            return dual_qkv_out
        s = x.shape[0]
'''
if new not in text:
    if old not in text: raise SystemExit('forward anchor missing')
    text=text.replace(old,new,1)
p.write_text(text)
print(p)
print(backup)
