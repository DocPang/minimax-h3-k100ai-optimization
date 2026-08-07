#!/usr/bin/env python3
import json, time, torch
import torch.nn.functional as F
from comfy_kitchen.backends.triton.quantization import int8_linear

M=12500; K=5376; H=56; D=128; HALF=H//2; INNER=H*D


def sync_all():
    for i in range(2): torch.cuda.synchronize(i)


def bench(fn,warmup=2,runs=5):
    for _ in range(warmup): fn()
    sync_all(); vals=[]; out=None
    for _ in range(runs):
        t=time.perf_counter(); out=fn(); sync_all(); vals.append((time.perf_counter()-t)*1000)
    vals.sort(); return vals[len(vals)//2], vals, out


def split_qkv(y, heads):
    chunk=heads*D
    q,k,v=y.split(chunk,dim=-1)
    return [z.view(1,M,heads,D).transpose(1,2) for z in (q,k,v)]


def main():
    torch.manual_seed(1234)
    x=torch.randn((M,K),device='cuda:0',dtype=torch.bfloat16)
    w=torch.randint(-127,128,(INNER*3,K),device='cuda:0',dtype=torch.int8)
    ws=(torch.rand((INNER*3,),device='cuda:0',dtype=torch.float32)*0.01+0.001)

    # Prepack head shards in [q|k|v] order.
    q0=slice(0,HALF*D); q1=slice(HALF*D,INNER)
    k0=slice(INNER,INNER+HALF*D); k1=slice(INNER+HALF*D,2*INNER)
    v0=slice(2*INNER,2*INNER+HALF*D); v1=slice(2*INNER+HALF*D,3*INNER)
    idx0=torch.cat([torch.arange(s.start,s.stop,device='cuda:0') for s in (q0,k0,v0)])
    idx1=torch.cat([torch.arange(s.start,s.stop,device='cuda:0') for s in (q1,k1,v1)])
    w0=w.index_select(0,idx0).contiguous(); s0=ws.index_select(0,idx0).contiguous()
    w1=w.index_select(0,idx1).to('cuda:1').contiguous(); s1=ws.index_select(0,idx1).to('cuda:1').contiguous()
    xr=torch.empty_like(x,device='cuda:1')
    qr_base=torch.empty((1,HALF,M,D),device='cuda:1',dtype=x.dtype)
    kr_base=torch.empty_like(qr_base); vr_base=torch.empty_like(qr_base)
    remote_stream=torch.cuda.Stream(device=1)

    def baseline():
        y=int8_linear(x,w,ws,out_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256)
        q,k,v=split_qkv(y,H)
        # Existing dual attention path with persistent remote buffers.
        with torch.cuda.device(1), torch.cuda.stream(remote_stream):
            qr_base.copy_(q[:,HALF:],non_blocking=True); kr_base.copy_(k[:,HALF:],non_blocking=True); vr_base.copy_(v[:,HALF:],non_blocking=True)
            ro=F.scaled_dot_product_attention(qr_base,kr_base,vr_base,dropout_p=0.0,is_causal=False)
        lo=F.scaled_dot_product_attention(q[:,:HALF],k[:,:HALF],v[:,:HALF],dropout_p=0.0,is_causal=False)
        remote_stream.synchronize(); rb=ro.to('cuda:0',non_blocking=True)
        return torch.cat((lo,rb),dim=1)

    def split_projection():
        torch.cuda.current_stream(0).synchronize()
        with torch.cuda.device(1), torch.cuda.stream(remote_stream):
            xr.copy_(x,non_blocking=True)
            yr=int8_linear(xr,w1,s1,out_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256)
            qr,kr,vr=split_qkv(yr,HALF)
            ro=F.scaled_dot_product_attention(qr,kr,vr,dropout_p=0.0,is_causal=False)
        yl=int8_linear(x,w0,s0,out_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256)
        ql,kl,vl=split_qkv(yl,HALF)
        lo=F.scaled_dot_product_attention(ql,kl,vl,dropout_p=0.0,is_causal=False)
        remote_stream.synchronize(); rb=ro.to('cuda:0',non_blocking=True)
        return torch.cat((lo,rb),dim=1)

    bms,bvals,bout=bench(baseline,1,3)
    sms,svals,sout=bench(split_projection,1,3)
    print(json.dumps({
        'baseline_ms':bms,'baseline_times':bvals,
        'split_projection_ms':sms,'split_times':svals,
        'speedup':bms/sms,
        'equal':torch.equal(bout,sout),
        'max_abs':float((bout-sout).abs().max().item()),
    },indent=2))

if __name__=='__main__': main()
