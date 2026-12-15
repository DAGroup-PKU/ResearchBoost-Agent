"""Verify 122B EP4 fused CUDA kernel placement and numerical output on synthetic routes."""
import importlib.util
import json
import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from statistics import median
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from ep4_native_policy import NativeEP4Routing
from sglang_route_trace import RouteCapture, decode_slots
from sglang_ep4 import assign_quarters, assign_replicated


def check(root, mixed, replicated=False):
    spec = importlib.util.spec_from_file_location("archived_ep4", root / "hopper_bf16_moe_smallm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jit = module.load_jit
    def load(*args, cuda_files, **kwargs):
        return jit(*args, cuda_files=[str(root/Path(f).name) for f in cuda_files], **kwargs)
    module.load_jit = load
    torch.manual_seed(122)
    width, middle = (2048,512) if replicated else (3072,1024)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(8,width, **opts)
    router = torch.zeros(256,width, **opts)
    x[:,:8] = torch.eye(8, **opts)
    for row in range(8):
        for lane in range(8):
            shard = (row+lane)%4 if mixed else 0
            router[shard*64+(row*7+lane)%64,row] = 1+lane/8
    gu = (torch.randn(2*middle,width,device="cuda") / width**0.5).bfloat16()
    down = (torch.randn(width,middle,device="cuda") / middle**0.5).bfloat16()
    h = F.linear(x.float(),gu.float()).reshape(8,middle,2)
    expert = F.linear(F.silu(h[:,:,0])*h[:,:,1],down.float())
    logits,ids = (x.float() @ router.float().T).topk(8)
    ref = expert * (logits.softmax(-1)*((ids%8+1)/8)).sum(-1,keepdim=True)
    sg,sd,gate = [torch.zeros(shape,**opts) for shape in ((middle//2,width),(width,middle//4),(width,))]
    flush = torch.empty(96<<20,device="cuda",dtype=torch.uint8)
    data = {}
    for variant in ((None,False,True) if replicated else (False,True)):
        local_only = variant is None
        ring = variant and not replicated
        if replicated and not local_only:
            os.environ["SGLANG_OPT_SM90_MOE_K34_V12_CPASYNC"] = str(int(variant))
            if variant:
                policy = NativeEP4Routing(root / "hopper_bf16_moe_smallm.cuh", replicated=True)
                work = policy.assign(tuple(map(tuple, ids.tolist())))
            else:
                work = assign_replicated(ids.tolist(),False)
        elif ring:
            policy = NativeEP4Routing(root / "hopper_bf16_moe_smallm.cuh")
            work = policy.assign(tuple(map(tuple, ids.tolist())))
        else:
            work = assign_quarters(ids.tolist(),False)
        parts, times, snapshots = [], [], []
        for rank in range(4):
            n = 256 if replicated and not local_only else (128 if ring else 64)
            w13 = gu.repeat(n,1,1)
            w2 = down[None] * ((torch.arange(n,device="cuda")%8+1)/8).bfloat16()[:,None,None]
            def run():
                if local_only:
                    return module.hopper_bf16_full_moe_coop(x,router,w13,w2,sg,sd,gate,rank*64,(rank+1)*64,skip_cast=True)
                if replicated:
                    return module.hopper_bf16_full_moe_rep4(x,router,w13,w2,sg,sd,gate,rank,skip_cast=True)
                return module.hopper_bf16_full_moe_ep4_h3072(x,router,w13,w2,sg,sd,gate,rank*64,(rank+1)*64,skip_cast=True)
            parts.append(run().clone())
            meta = module._get_full_workspace(x.device,256,middle,middle//4,width)[2].cpu()
            active = int(meta[0])
            observed = {}
            for i in range(active):
                start,end = 0,4
                if ring and i >= int(meta[1]):
                    entry = int(meta[3]) >> (8*(i-int(meta[1])))
                    start = entry & 15
                    end = start + ((entry>>4)&15)
                if replicated and variant and i >= int(meta[1]):
                    start,end = rank,rank+1
                observed[int(meta[4+i])] = (start,end,int(meta[68+i]))
            assert observed == work[rank], (rank, observed, work[rank])
            observer = RouteCapture(1,x.device)
            audit = torch.cuda.CUDAGraph()
            with torch.cuda.graph(audit):
                run()
                observer.record(0,module._get_full_workspace(x.device,256,middle,middle//4,width)[2])
            audit.replay()
            snapshots.append(observer.snapshot())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = run()
            graph.replay()
            torch.testing.assert_close(result,parts[-1],atol=1e-6,rtol=1e-5)
            samples = []
            for _ in range(7):
                a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                flush.fill_(1)
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                samples.append(a.elapsed_time(b)*1000)
            times.append(median(samples))
        resident = [list(range(256)) if replicated and not local_only else [(r*64+i)%256 for i in range(n)] for r in range(4)]
        captured = decode_slots(snapshots,[resident],len(x),8)
        torch.testing.assert_close(captured[0],ids.cpu())
        err = float((sum(parts)-ref).norm()/ref.norm())
        assert 0 <= err < 0.025, err
        label = ("split" if variant else "round_robin") if replicated else ("ring" if ring else "primary")
        if local_only:
            label = "primary"
        data[label] = dict(changed_replica=bool(replicated and variant and work != assign_replicated(ids.tolist(), True)),
                    changed_quarters=bool(ring and work != assign_quarters(ids.tolist(), True)),
                    relative_l2=err, rank_median_us=times,
                    width=width, rows=len(x), work_by_rank=[sorted((slot,*v) for slot,v in r.items()) for r in work],
                    quarters_by_rank=[sum(b-a for a,b,c in rank.values()) for rank in work])
    return data


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    replicated = "--replicated" in sys.argv[2:]
    with TemporaryDirectory() as temp:
        whole_only = "--whole-expert-control" in sys.argv[2:]
        rotate = "--rotate-replicas-control" in sys.argv[2:]
        if whole_only or rotate:
            root = Path(shutil.copytree(root, Path(temp) / "source"))
            header = root / "hopper_bf16_moe_smallm.cuh"
            source = header.read_text()
            marker = "const uint32_t own_y4 = static_cast<uint32_t>(y4[ep_rank]);"
            if rotate:
                assert replicated and not whole_only
                start = source.index("moe_k12_cluster16_rep4_v3_kernel(")
                tail = source[start:]
                target = "if ((gidx & 3u) == ep_rank)"
                site = tail.index(target, tail.index("if (gidx < full_lim)"))
                tail = tail[:site] + tail[site:].replace(target, "if (((gidx+1u) & 3u) == ep_rank)", 1)
                header.write_text(source[:start] + tail)
            else:
                assert source.count(marker) == 1
                header.write_text(source.replace(marker, "for (int r=0;r<4;++r) y4[r] &= ~3;\n" + marker))
        data = dict(device=torch.cuda.get_device_name(), skewed=check(root,False,replicated),
                    mixed=check(root,True,replicated))
        if whole_only:
            assert data["skewed"]["ring"]["changed_quarters"]
        if rotate:
            assert all(data[k]["split"]["changed_replica"] for k in ("mixed", "skewed"))
        print(json.dumps(data), flush=True)
