import json, statistics, time
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from comfy_kitchen.backends.eager import quantization as eager
from comfy_kitchen.backends.triton.quantization import triton_quantize_rowwise

@triton.jit
def maxabs_bf16_kernel(x_ptr, max_ptr, cols: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, block)
    x = tl.load(x_ptr + row * cols + offs, mask=offs < cols, other=0.0)
    mx = tl.max(tl.abs(x), axis=0).to(tl.bfloat16)
    tl.store(max_ptr + row, mx)

@triton.jit
def quant_from_scale_kernel(x_ptr, q_ptr, scale_ptr, cols: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, block)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)
    scale_math = tl.load(scale_ptr + row).to(tl.bfloat16)
    qf = (x / scale_math).to(tl.bfloat16)
    qi = tl.clamp(libdevice.nearbyint(qf.to(tl.float32)), -128.0, 127.0).to(tl.int8)
    tl.store(q_ptr + row * cols + offs, qi, mask=mask)

def exact_split(x):
    rows, cols = x.shape
    block = triton.next_power_of_2(cols)
    mx = torch.empty((rows,1), device=x.device, dtype=torch.bfloat16)
    q = torch.empty_like(x, dtype=torch.int8)
    maxabs_bf16_kernel[(rows,)](x,mx,cols=cols,block=block,num_warps=8)
    # Keep the exact eager FP32 operation order.
    scale = (mx.float() / 127.0).clamp(min=1e-30)
    quant_from_scale_kernel[(rows,)](x,q,scale,cols=cols,block=block,num_warps=8)
    return q,scale

def timed(fn, warm=2, reps=7):
    for _ in range(warm): y=fn()
    torch.cuda.synchronize(); vals=[]
    for _ in range(reps):
        t=time.perf_counter(); y=fn(); torch.cuda.synchronize(); vals.append((time.perf_counter()-t)*1000)
    return statistics.median(vals),min(vals),vals,y

torch.manual_seed(1234)
out=[]
for m,k in [(8175,5376),(8175,14336),(12500,5376),(12500,14336)]:
    x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
    te=eager.quantize_int8_rowwise(x)
    a=timed(lambda:eager.quantize_int8_rowwise(x))
    b=timed(lambda:triton_quantize_rowwise(x))
    c=timed(lambda:exact_split(x))
    q,s=c[3]
    out.append({
      'shape':[m,k],
      'eager_ms':a[0], 'triton_current_ms':b[0], 'exact_split_ms':c[0],
      'speedup_vs_eager':a[0]/c[0],
      'q_equal':bool(torch.equal(q,te[0])),
      'scale_equal':bool(torch.equal(s,te[1])),
      'q_diff':int((q!=te[0]).sum()),
      'scale_diff':int((s!=te[1]).sum()),
      'scale_max_abs':float((s-te[1]).abs().max()),
    })
    del x,te,a,b,c,q,s
    torch.cuda.empty_cache()
print(json.dumps(out,indent=2))
