"""Replay learned per-token routes through the archived EP4 CUDA kernels and verify the work on each rank."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pkg"))
from sglang_ep4 import assign_quarters, assign_replicated
from low_batch_cost import LowBatchCost, features
from sglang_route_trace import RouteCapture, decode_slots


@torch.inference_mode()
def run(source, selected, calibration):
    steps,layers,rows,lanes = selected.shape
    if (layers,rows,lanes) not in ((40,8,8),(48,8,8)):
        raise ValueError("Expected learned 35B or 122B BS8 route selections")
    small = layers==40
    width,middle = (2048,512) if small else (3072,1024)
    spec = importlib.util.spec_from_file_location("historical",source/"hopper_bf16_moe_smallm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    load = mod.load_jit
    def compile_kernel(*args,cuda_files,**kw):
        return load(*args,cuda_files=[str(source/Path(f).name) for f in cuda_files],**kw)
    mod.load_jit = compile_kernel
    opts=dict(dtype=torch.bfloat16,device="cuda")
    torch.manual_seed(122)
    x=torch.randn(rows,width,**opts)
    x[:,:rows]=torch.eye(rows,**opts)
    router=torch.zeros(256,width,**opts)
    # Place each token's prescribed logits in its own input dimension.
    right=torch.arange(rows,device="cuda")[:,None]
    scores=torch.arange(8,0,-1,device="cuda",dtype=x.dtype).expand(rows,-1)
    sg,sd,gate=[torch.zeros(shape,**opts) for shape in ((middle//2,width),(width,middle//4),(width,))]
    flush=torch.empty(96<<20,device="cuda",dtype=torch.uint8)
    data={}
    for backup in (False,True):
        mode=("replicated" if small else "ring") if backup else "primary"
        slots=(256 if small else 128) if backup else 64
        resident=[list(range(256)) if slots==256 else [(r*64+i)%256 for i in range(slots)] for r in range(4)]
        delay=torch.empty(4,steps,layers,dtype=torch.float64)
        snapshots=[[None]*4 for _ in range(steps)]
        samples=[]
        estimates = torch.full_like(delay,float("nan"))
        fit = LowBatchCost(calibration[mode]) if calibration else None
        w13=torch.randn(slots,2*middle,width,**opts)
        w2=torch.randn(slots,width,middle,**opts)
        os.environ["SGLANG_OPT_SM90_MOE_K34_V12_CPASYNC"]=str(int(small and backup))
        for rank in range(4):
            def kernel():
                args=(x,router,w13,w2,sg,sd,gate)
                if slots==256:
                    return mod.hopper_bf16_full_moe_rep4(*args,rank,skip_cast=True)
                op=mod.hopper_bf16_full_moe_coop if small else mod.hopper_bf16_full_moe_ep4_h3072
                return op(*args,rank*64,(rank+1)*64,skip_cast=True)
            router.zero_()
            router[selected[0,0].cuda(),right]=scores
            kernel()
            timed=torch.cuda.CUDAGraph()
            with torch.cuda.graph(timed):
                kernel()
            meta=mod._get_full_workspace(x.device,256,middle,middle//4,width)[2]
            for step in range(steps):
                observer=RouteCapture(layers,x.device)
                for layer,ids in enumerate(selected[step]):
                    router.zero_()
                    router[ids.cuda(),right]=scores
                    timed.replay()
                    observer.record(layer,meta)
                    times=[]
                    for _ in range(3):
                        begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        flush.fill_(1)
                        begin.record()
                        timed.replay()
                        end.record()
                        end.synchronize()
                        times.append(begin.elapsed_time(end)*1000)
                    delay[rank,step,layer]=median(times)
                snapshots[step][rank]=observer.snapshot()
        for step,observations in enumerate(snapshots):
            captured=decode_slots(observations,[resident]*layers,rows,8)
            torch.testing.assert_close(captured,selected[step])
            for layer,ids in enumerate(captured):
                predicted=assign_replicated(ids.tolist(),True) if slots==256 else assign_quarters(ids.tolist(),backup)
                for rank,work in enumerate(predicted):
                    words=observations[rank][layer]
                    packed={int(words[4+i]):int(words[68+i]) for i in range(int(words[0]))}
                    assert packed=={idx:c for idx,(_,_,c) in work.items()}
                    if fit:
                        us=fit.estimate(work)
                        if us is not None:
                            estimates[rank,step,layer]=us
                    else:
                        samples.append(dict(features=features(work),us=float(delay[rank,step,layer])))
        max_by_layer=delay.max(0).values
        data[mode]=dict(sum_layer_max_ms=(max_by_layer.sum(-1)/1000).tolist(),
                        sum_layer_max_minus_mean_us=(max_by_layer-delay.mean(0)).sum(-1).tolist())
        if fit:
            covered=estimates.isfinite()
            data[mode]["covered"]=int(covered.sum())
            data[mode]["total"]=covered.numel()
            if covered.any():
                data[mode]["median_rank_relative_error"]=float(((estimates[covered]-delay[covered]).abs()/delay[covered]).median())
            if covered.all():
                data[mode]["estimated_sum_layer_max_ms"]=(estimates.max(0).values.sum(-1)/1000).tolist()
        else:
            data[mode]["samples"]=samples
    return dict(device=torch.cuda.get_device_name(), layers=layers, steps=steps, rows=rows, results=data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("trace",type=Path,nargs="?")
    p.add_argument("--synthetic-layers",type=int,choices=(40,48))
    p.add_argument("--fit",type=Path)
    p.add_argument("--save-calibration",type=Path)
    a=p.parse_args()
    if a.trace:
        chosen=torch.load(a.trace,weights_only=True)["selected"]
    else:
        # Independently vary popularity and primary-shard skew for calibration.
        if a.synthetic_layers is None:
            p.error("supply a trace or --synthetic-layers")
        gen=torch.Generator().manual_seed(772)
        chosen=torch.empty((4,a.synthetic_layers,8,8),dtype=torch.long)
        for step,layer in ((s,l) for s in range(4) for l in range(a.synthetic_layers)):
            span=(8,12,24,48,64,96,128,192,256)[layer%9]
            start=(step*64+17*(layer//9))%256
            for row in range(8):
                if step==3:
                    # Reuse fixed experts on every row and interleave distinct experts
                    # between them in logical-ID order. Sweep the number and spacing.
                    common=layer%9
                    gap=(layer//9)%4+2
                    fixed=torch.arange(common)*gap
                    other=torch.arange(256)
                    other=other[~torch.isin(other,fixed)]
                    base=row*(8-common)
                    routes=torch.cat((fixed,other[base:base+8-common]))
                    chosen[step,layer,row]=(routes+start)%256
                else:
                    chosen[step,layer,row]=(torch.randperm(span,generator=gen)[:8]+start)%256
    data=run(a.source,chosen,json.loads(a.fit.read_text()) if a.fit else None)
    if a.save_calibration:
        if a.trace:
            p.error("only synthetic runs may write calibration samples")
        a.save_calibration.write_text(json.dumps({k:v["samples"] for k,v in data["results"].items()}))
    for v in data["results"].values():
        v.pop("samples",None)
    print(json.dumps(data),flush=True)
