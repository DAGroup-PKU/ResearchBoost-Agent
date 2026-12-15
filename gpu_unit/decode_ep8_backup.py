"""Compare the original 397B fused kernel with and without backups on identical synthetic inputs."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch.nn.functional as F


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_route_trace import RouteCapture, decode_slots
from sglang_ep8 import assign
from ep8_native_policy import NativeEP8Policy


def measure(directory, mixed):
    spec = importlib.util.spec_from_file_location("archived_ep8", directory / "hopper_bf16_moe_smallm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jit = mod.load_jit
    def load(name, *args, cuda_files, **kwargs):
        paths = [directory / Path(f).name for f in cuda_files]
        digest = sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()[:16]
        return jit(f"{name}_{digest}", *args, cuda_files=list(map(str, paths)), **kwargs)
    mod.load_jit = load
    torch.manual_seed(122)
    width, middle, rows = 4096, 1024, 8
    def rand(*shape):
        return (torch.randn(shape, device="cuda") * width**-0.5).bfloat16()
    x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    router = torch.zeros(512, width, device="cuda", dtype=x.dtype)
    # Deterministic distinct top-10 per token. Concentrate on home rank 0.
    x[:, :rows] = torch.eye(rows, device="cuda", dtype=x.dtype)
    for row in range(rows):
        for lane in range(10):
            router[((row*7+lane)%64 + (64*((row+lane)%8) if mixed else 0)),row] = 1.0 + lane/8
    gu = rand(2*middle, width)
    down = rand(width, middle)
    hidden = F.linear(x.float(), gu.float()).reshape(rows, middle, 2)
    expert = F.linear(F.silu(hidden[:,:,0]) * hidden[:,:,1], down.float())
    logits, ids = (x.float() @ router.float().T).topk(10)
    scales = (ids % 8 + 1).float() / 8
    ref = expert * (logits.softmax(-1) * scales).sum(-1, keepdim=True)
    sg, sd, gate = [torch.zeros(shape,device="cuda",dtype=x.dtype) for shape in ((256,width),(width,128),(width,))]
    out = {}
    policy = NativeEP8Policy(directory / "hopper_bf16_moe_ep8_h4096.cuh")
    for replicas in (0,21):
        parts, times, snapshots = [], [], []
        resident = [list(range(r*64,r*64+64)) +
                    [((r-1-j%7)%8)*64+j for j in range(replicas)] for r in range(8)]
        selected = ids.cpu().tolist()
        assignments = policy.assign(selected, resident)
        for rank in range(8):
            owners = list(range(rank*64, rank*64+64))
            copies = [((rank-1-j%7)%8)*64+j for j in range(replicas)]
            def weights(indices):
                multiplier = torch.tensor([((j%8)+1)/8 for j in indices],device="cuda",dtype=x.dtype)
                return gu.repeat(len(indices),1,1), down[None] * multiplier[:,None,None]
            w13,w2 = weights(owners)
            b13,b2 = weights(copies) if copies else (None,None)
            def run():
                return mod.hopper_bf16_full_moe_ep8(x,router,w13,w2,sg,sd,gate,rank*64,(rank+1)*64,
                                                     skip_cast=True,w13_backup=b13,w2_backup=b2)
            parts.append(run().float().clone())
            meta = mod._get_ep8_workspace(x.device)[0].cpu()
            active = int(meta[0])
            observed = dict(zip(meta[4:4+active].tolist(), meta[68:68+active].tolist()))
            assert active == len(observed) and observed == assignments[rank], (rank, observed, assignments[rank])
            observer = RouteCapture(1,x.device)
            audit = torch.cuda.CUDAGraph()
            with torch.cuda.graph(audit):
                run()
                observer.record(0,mod._get_ep8_workspace(x.device)[0])
            audit.replay()
            snapshots.append(observer.snapshot())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = run()
            graph.replay()
            torch.testing.assert_close(graph_out, parts[-1], atol=0, rtol=0)
            samples = []
            flush = torch.empty(96<<20,device="cuda",dtype=torch.uint8)
            for _ in range(7):
                start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                flush.fill_(1)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end)*1000)
            times.append(median(samples))
        captured = decode_slots(snapshots,[resident],len(x),10)
        torch.testing.assert_close(captured[0],ids.cpu())
        result = torch.stack(parts).sum(0)
        error = float((result-ref).norm()/ref.norm())
        assert 0 <= error < 0.025, (replicas,error)
        out[replicas] = dict(changed_from_reference=assignments != assign(selected, resident), relative_l2=error, rank_median_us=times, active_by_rank=list(map(len, assignments)))
    return dict(device=torch.cuda.get_device_name(), rows=rows, timing="cuda_graph", eviction_mib=96, results=out)


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve()
    print(json.dumps({name: measure(source, mixed) for name, mixed in (("skewed", False), ("mixed", True))}),flush=True)
