"""Run the actual archived sequence-parallel GDN on synthetic BF16 inputs."""
import json
import os
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
from slime_plugins.models import qwen3_5 as archive

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "pkg"))
from kernel_storage import profile_peak, record


def measure(directory, local_rows):
    rank, size = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    torch.manual_seed(122)
    text = json.loads((Path(directory) / "config.json").read_text())["text_config"]
    cfg = SimpleNamespace(**text)
    cfg.dtype = torch.bfloat16
    model = archive.Qwen3_5GatedDeltaNet(cfg,0).to("cuda", torch.bfloat16)
    x = torch.randn(local_rows,1,cfg.hidden_size,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    grad = torch.randn_like(x)
    ends = [0,local_rows*size]
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor(ends,device="cuda",dtype=torch.int32),cu_seqlens_q_cpu=ends)
    profiles = {}
    def captured(name, operation, operands):
        # Only this diagnostic pass profiles the internal allocation peaks.
        peaks = profile_peak(operation, operands)
        out, spec = record(operation, operands)
        spec["peak_delta_bytes"] = peaks
        profiles[name] = spec
        return out
    raw = model.chunk_gated_delta_rule
    def capture(q,k,v,g,beta,A_log,dt_bias,**kw):
        def call(q,k,v,g,b,A,dt):
            return raw(q,k,v,g=g,beta=b,A_log=A,dt_bias=dt,**kw)[0]
        out = captured("recurrence",call,(q,k,v,g,beta,A_log,dt_bias))
        return out,None
    conv = archive.fast_causal_conv1d_cp
    def capture_conv(qkv,weight,act,context):
        out = captured("conv",lambda x,w: conv(x,w,act,context),(qkv,weight))
        return out
    norm = model.norm.forward
    def capture_norm(x,z):
        def call(x,z,weight):
            return norm(x,z)
        y = captured("norm",call,(x,z,model.norm.weight))
        return y
    model.norm.forward = capture_norm
    model.chunk_gated_delta_rule = capture
    archive.fast_causal_conv1d_cp = capture_conv
    def forward():
        return model.forward_cp_seqcp(x,packed,dist.group.WORLD)
    y = forward()
    y.backward(grad)
    if not torch.isfinite(y).all() or not torch.isfinite(x.grad).all():
        raise ValueError("Nonfinite GDN values")
    model.norm.forward = norm
    model.chunk_gated_delta_rule = raw
    archive.fast_causal_conv1d_cp = conv
    # Independent whole-layer observation with the native operators restored.
    y, whole = record(lambda hs,*params: model.forward_cp_seqcp(hs,packed,dist.group.WORLD),
                      (x,*model.parameters()))
    resident = {d["store"] for d in whole["inputs"][1:]}
    retained = sum({d["store"]:d["nbytes"] for d in whole["saved"] if d["store"] not in resident}.values())
    y.backward(grad)
    times = []
    live_bytes = []
    for _ in range(6):
        del y
        model.zero_grad(set_to_none=True)
        x.grad = None
        dist.barrier()
        a,b,c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        a.record()
        y = forward()
        b.record()
        forward_peak = torch.cuda.max_memory_allocated() - initial
        y.backward(grad)
        c.record()
        c.synchronize()
        live_bytes.append((forward_peak, torch.cuda.max_memory_allocated() - initial))
        times.append((a.elapsed_time(b)*1000,b.elapsed_time(c)*1000))
    return dict(rank=rank,world=size,rows=local_rows,ends=ends,retained_bytes=retained,profiles=profiles,samples_us=times,
                median_us=list(map(statistics.median,zip(*times))),
                forward_and_step_peak_delta_bytes=live_bytes)


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",device_id=torch.device("cuda",rank))
    try:
        e = measure(sys.argv[1],int(sys.argv[2]))
        res = [None]*dist.get_world_size() if rank == 0 else None
        dist.gather_object(e,res,dst=0)
        if rank == 0:
            print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),entries=res)))
    finally:
        dist.destroy_process_group()
