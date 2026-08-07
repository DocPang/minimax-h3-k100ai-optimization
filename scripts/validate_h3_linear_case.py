import argparse, gc, json, statistics, time
import torch
from comfy_kitchen.backends.eager import quantization as eager
from comfy_kitchen.backends.triton import quantization as tri

ap=argparse.ArgumentParser()
ap.add_argument('--m',type=int,required=True)
ap.add_argument('--input-k',type=int,required=True)
ap.add_argument('--n',type=int,required=True)
ap.add_argument('--act',default='none')
a=ap.parse_args()
act=None if a.act=='none' else a.act
weight_k=a.input_k//2 if act=='swiglu' else a.input_k
torch.manual_seed(20260805+a.m+a.input_k+a.n)
x=torch.randn((a.m,a.input_k),device='cuda',dtype=torch.bfloat16)
w=torch.randint(-127,128,(a.n,weight_k),device='cuda',dtype=torch.int8)
ws=torch.rand((a.n,),device='cuda',dtype=torch.float32)*0.02+0.001

ref=eager.int8_linear(x,w,ws,None,torch.bfloat16,convrot=True,convrot_groupsize=256,input_act=act)
new=tri.int8_linear(x,w,ws,None,torch.bfloat16,convrot=True,convrot_groupsize=256,input_act=act)
torch.cuda.synchronize()
equal=bool(torch.equal(new,ref))
diff_count=0
if not equal:
    diff_count=sum(int((new[i:i+128]!=ref[i:i+128]).sum()) for i in range(0,a.m,128))
del ref,new
gc.collect(); torch.cuda.empty_cache()

def timed(fn,reps=3):
    y=fn(); torch.cuda.synchronize(); del y; torch.cuda.empty_cache()
    vals=[]
    for _ in range(reps):
        t=time.perf_counter(); y=fn(); torch.cuda.synchronize(); vals.append((time.perf_counter()-t)*1000); del y
    torch.cuda.empty_cache()
    return statistics.median(vals),min(vals),vals

new_t=timed(lambda:tri.int8_linear(x,w,ws,None,torch.bfloat16,convrot=True,convrot_groupsize=256,input_act=act))
eager_t=timed(lambda:eager.int8_linear(x,w,ws,None,torch.bfloat16,convrot=True,convrot_groupsize=256,input_act=act))
print(json.dumps({
 'shape':[a.m,a.input_k,weight_k,a.n], 'act':act,
 'equal':equal,'diff_count':diff_count,
 'new_ms':new_t[0],'eager_ms':eager_t[0],'speedup_vs_eager':eager_t[0]/new_t[0],
 'new_times':new_t[2],'eager_times':eager_t[2]
},indent=2))
