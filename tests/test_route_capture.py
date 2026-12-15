"""A captured workspace can be reused across layers and decode steps without losing token identity."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pkg"))
from sglang_route_trace import RouteCapture,decode_slots


def main():
    capture=RouteCapture(2,"cuda")
    workspace=torch.zeros(2048,dtype=torch.int32,device="cuda")
    replacement=torch.zeros_like(workspace)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture.record(0,workspace)
        capture.record(1,replacement)
    def fill(t,offset):
        t[0]=8
        t[4:12]=torch.arange(offset,offset+8,device=t.device)
        t[68:76]=1
        t[132:196:8]=torch.arange(8,device=t.device)
    residents=[[list(range(16))]]*2
    prev=None
    for a,b in ((0,8),(8,0)):
        fill(workspace,a)
        fill(replacement,b)
        graph.replay()
        snapshot=capture.snapshot()
        out=decode_slots([snapshot],residents,1,8)
        assert out[0,0].tolist()==list(range(a,a+8))
        assert out[1,0].tolist()==list(range(b,b+8))
        if prev is not None:
            assert not torch.equal(snapshot,prev)
            torch.testing.assert_close(decode_slots([prev],residents,1,8),out.flip(0))
        prev=snapshot
    # Detect missing and conflicting experts even when other slots were filled correctly.
    prev[0,132]=1
    try:
        decode_slots([prev],residents,1,8)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected contradictory token lanes to fail")
    print("CUDA graph captured both layers and both decode steps without snapshot aliasing.")


if __name__=="__main__":
    main()
