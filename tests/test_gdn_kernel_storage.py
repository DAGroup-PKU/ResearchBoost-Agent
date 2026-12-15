"""Check retained CUDA storage and alias identity on CPU shape-only autograd."""
import json
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root / "pkg"))
from kernel_storage import record, replay


def run(profile):
    rows = 16384
    base = torch.empty(1,rows,12288,device="meta",dtype=torch.bfloat16)
    q,k,v = base.split((2048,2048,8192),dim=-1)
    b,a = torch.empty(1,rows,128,dtype=torch.bfloat16,device="meta").split(64,dim=-1)
    inputs = [q.reshape(1,rows,16,128),k.reshape(1,rows,16,128),v.reshape(1,rows,64,128),a,b,
              torch.empty(64,device="meta"),torch.empty(64,device="meta")]
    inputs = [x.detach().requires_grad_() for x in inputs]
    captured = []
    def pack(t):
        captured.append((t.untyped_storage()._cdata,t.untyped_storage().nbytes(),t.shape,t.stride(),t.storage_offset()))
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        out = replay(profile, inputs)
    assert len(captured)==len(profile["saved"])
    identity = {d["store"]:t.untyped_storage()._cdata for d,t in zip(profile["inputs"],inputs)}
    for (storage,size,shape,stride,offset),d in zip(captured,profile["saved"]):
        assert (size,list(shape),list(stride),offset)==(d["nbytes"],d["shape"],d["stride"],d["offset"])
        assert identity.setdefault(d["store"],storage)==storage
    assert len(set(identity.values()))==len(identity)
    out.sum().backward()
    assert all(x.grad is not None for x in inputs)
    try:
        replay(profile, [inputs[0].contiguous(),*inputs[1:]])
    except ValueError:
        pass
    else:
        raise AssertionError("Uncalibrated storage layout was accepted")
    print(f"Replayed {len(captured)} saved tensors, {sum(dict((s,n) for s,n,*_ in captured).values())} unique saved bytes")


def check_transient_peak():
    from torch.distributed._tools.mem_tracker import MemTracker

    x = torch.empty(12, device="meta", requires_grad=True)
    incoming = torch.ones_like(x)
    _, profile = record(torch.square, (x,))
    profile["peak_delta_bytes"] = {"forward": 4096, "backward": 8192}
    tracker = MemTracker()
    tracker.track_external(x, incoming)
    initial = tracker.get_tracker_snapshot()[x.device]["Total"]
    with tracker:
        y = replay(profile, (x,))
        assert tracker.get_tracker_snapshot("peak")[x.device]["Total"] == initial + 4096
        before_backward = tracker.get_tracker_snapshot()[x.device]["Total"]
        y.backward(incoming)
        assert tracker.get_tracker_snapshot("peak")[x.device]["Total"] == before_backward + 8192


def check_buffer_views():
    a, b = (torch.empty(4, requires_grad=True) for _ in range(2))
    _, profile = record(torch.mul, (a, b))
    buffer = torch.empty(32, device="meta")
    a, b = (buffer[n:n+4].detach().requires_grad_() for n in (8, 16))
    captured = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: captured.append(t) or t.detach(), lambda t: t):
        out = replay(profile, (a, b), buffer_views=(0, 1))
    assert sorted(t.storage_offset() for t in captured) == [8, 16]
    assert all(t.untyped_storage()._cdata == buffer.untyped_storage()._cdata for t in captured)
    out.sum().backward()
    try:
        replay(profile, (a, buffer[10:14]), buffer_views=(0, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping parameter buffers accepted")


if __name__ == "__main__":
    check_buffer_views()
    check_transient_peak()
    run(json.loads((root/"gpu_unit/data/train_gdn_local_sm90.json").read_text())["entries"][0]["storage"])
