"""Verify CP recurrence summaries against serial BPTT for packed, crossing and reset sequences."""
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "pkg"))
from training_gdn import recurrence, cp_recurrence


def worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://"+store, rank=rank, world_size=8)
    try:
        rows, heads, groups, dim = 7, 2, 4, 8
        seq = rows*8
        ends = [0,11,14,42,56]
        torch.manual_seed(122)
        shapes = [(1,seq,heads,dim)]*2 + [(1,seq,groups,dim)] + [(1,seq,groups)]*2 + [(groups,)]*2
        full = [torch.randn(s).requires_grad_() for s in shapes]
        dy = torch.randn_like(full[2])
        ref = recurrence(*full, ends)
        ref.backward(dy)
        segment = slice(rank*rows,(rank+1)*rows)
        local = [(x[:,segment] if x.ndim > 1 else x).detach().contiguous().requires_grad_() for x in full]
        out = cp_recurrence(*local, (dist.group.WORLD, ends))
        out.backward(dy[:,segment])
        torch.testing.assert_close(out, ref[:,segment], atol=2e-6, rtol=1e-4)
        for x,s in zip(local,full):
            if x.ndim == 1:
                dist.all_reduce(x.grad)
            torch.testing.assert_close(x.grad, s.grad[:,segment] if x.ndim>1 else s.grad, atol=4e-6,rtol=1e-4)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker,args=(os.path.join(tmp,"store"),),nprocs=8,start_method="fork")
    print("Eight-rank packed GDN matched serial outputs and gradients across sequence boundaries.")
