#!/usr/bin/env python3
import json
import os
import time
import torch
import torch.nn.functional as F


def sync_all():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def bench(fn, warmup=3, runs=7):
    for _ in range(warmup):
        fn()
    sync_all()
    vals=[]
    out=None
    for _ in range(runs):
        t0=time.perf_counter()
        out=fn()
        sync_all()
        vals.append((time.perf_counter()-t0)*1000)
    vals.sort()
    return vals[len(vals)//2], vals, out


def main():
    assert torch.cuda.device_count() >= 2
    result={
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "devices": [torch.cuda.get_device_name(i) for i in range(2)],
    }
    try:
        result["peer_0_to_1"] = bool(torch.cuda.can_device_access_peer(0,1))
        result["peer_1_to_0"] = bool(torch.cuda.can_device_access_peer(1,0))
    except Exception as e:
        result["peer_error"] = repr(e)

    # Measure one-way copies representative of half of H3 Q/K/V heads.
    copy_runs=[]
    for mb in (64, 128, 256, 384):
        elems=mb*1024*1024//2
        x=torch.empty(elems, dtype=torch.bfloat16, device="cuda:0")
        y=torch.empty(elems, dtype=torch.bfloat16, device="cuda:1")
        def cp():
            y.copy_(x, non_blocking=True)
            return y
        ms, vals, _=bench(cp, warmup=3, runs=9)
        copy_runs.append({"mb":mb,"median_ms":ms,"gbps":mb/1024/(ms/1000),"times_ms":vals})
        del x,y
    result["copies_0_to_1"]=copy_runs

    attn=[]
    for s in (8175,12500):
        h=56; d=128
        torch.manual_seed(123)
        q=torch.randn((1,h,s,d), dtype=torch.bfloat16, device="cuda:0")
        k=torch.randn_like(q); v=torch.randn_like(q)
        scale=d**-0.5
        def single():
            return F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False,scale=scale)
        single_ms,_,single_out=bench(single,warmup=2,runs=5)

        h0=h//2
        q0,k0,v0=q[:,:h0],k[:,:h0],v[:,:h0]
        # Persist remote buffers to avoid allocations in the timed region.
        q1=torch.empty_like(q[:,h0:], device="cuda:1")
        k1=torch.empty_like(k[:,h0:], device="cuda:1")
        v1=torch.empty_like(v[:,h0:], device="cuda:1")
        o1=torch.empty_like(q1)
        s0=torch.cuda.Stream(device=0)
        s1=torch.cuda.Stream(device=1)

        def split_sync_copy():
            # Copies and both attention halves are launched independently.
            with torch.cuda.stream(s1):
                q1.copy_(q[:,h0:], non_blocking=True)
                k1.copy_(k[:,h0:], non_blocking=True)
                v1.copy_(v[:,h0:], non_blocking=True)
                r1=F.scaled_dot_product_attention(q1,k1,v1,dropout_p=0.0,is_causal=False,scale=scale)
            with torch.cuda.stream(s0):
                r0=F.scaled_dot_product_attention(q0,k0,v0,dropout_p=0.0,is_causal=False,scale=scale)
            s0.synchronize(); s1.synchronize()
            with torch.cuda.stream(s0):
                back=r1.to("cuda:0", non_blocking=True)
            s0.synchronize()
            return torch.cat((r0,back),dim=1)
        split_ms,split_vals,split_out=bench(split_sync_copy,warmup=2,runs=5)
        eq=torch.equal(single_out,split_out)
        max_abs=float((single_out-split_out).abs().max().item())
        attn.append({
            "seq":s,
            "single_ms":single_ms,
            "split_ms":split_ms,
            "speedup":single_ms/split_ms,
            "split_times_ms":split_vals,
            "equal":eq,
            "max_abs":max_abs,
        })
        del q,k,v,q1,k1,v1,o1,single_out,split_out
        torch.cuda.empty_cache()
    result["attention"]=attn
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
