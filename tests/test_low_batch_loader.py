"""Verify archived pre-pool allocation, zero-copy views and physical owners with real Gloo transfers."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_weight_loader import ExpertMatrices, resident_bytes, weight_loader


def worker(rank, size, width, middle, layers, source, store):
    dist.init_process_group("gloo", init_method="file://"+store, rank=rank, world_size=size)
    try:
        group = dist.group.WORLD
        enabled = {"SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED": "1", "SGLANG_OPT_SM90_MOE_REP4": "1", "SGLANG_OPT_SM90_BF16_FULL_MOE": "1",
                   "SGLANG_OPT_SM90_MOE_EP8_BACKUP_R": "21"}
        apply, finish, traffic = weight_loader(source, group, enabled)
        control, _, untouched = weight_loader(source, group, {})
        def layer():
            ids = torch.arange(rank*64, (rank+1)*64)
            return SimpleNamespace(w13_weight=ExpertMatrices((64,2*middle,width), ids.clone()),
                                   w2_weight=ExpertMatrices((64,width,middle), ids.clone()))
        baseline = layer()
        control(baseline)
        base = resident_bytes(baseline)
        assert not untouched
        extra = 0
        loaded = []
        for i in range(layers):
            value = layer()
            apply(value)
            loaded.append(value)
            if width == 4096:
                assert value._ep8_backup_r == 21
                if i < 50:
                    owners = [((rank-1-j%7)%8)*64+j for j in range(21)]
                    assert value._w13_ep8_backup.labels.tolist() == owners
                else:
                    assert not hasattr(value, "_w13_ep8_backup")
            else:
                if width == 2048:
                    a, b = value._w13_rep_full, value._w2_rep_full
                    owners = list(range(256))
                else:
                    a, b = value._w13_ring2, value._w2_ring2
                    owners = [(rank*64+j)%256 for j in range(128)]
                assert a.labels.tolist() == b.labels.tolist() == owners
                assert value.w13_weight.labels.tolist() == value.w2_weight.labels.tolist() == list(range(rank*64,rank*64+64))
            extra += resident_bytes(value) - base
        expected = {2048: 45*2**30, 3072: 54*2**30, 4096: 50*21*16*2**20}[width]
        assert extra == expected and traffic
        if rank == 0:
            print(width, "pre-pool extra GiB/rank", extra/2**30, flush=True)
        if width == 4096:
            model = SimpleNamespace(hidden_size=width, layers=[SimpleNamespace(mlp=SimpleNamespace(experts=v)) for v in loaded])
            finish(model)
            owners = [((rank-1-j%7)%8)*64+j for j in range(21)]
            for value in loaded:
                assert value._w13_ep8_backup.labels.tolist() == value._w2_ep8_backup.labels.tolist() == owners
            complete = sum(resident_bytes(value)-base for value in loaded)
            assert complete == 60*21*24*2**20
            previous_ops = len(traffic)
            finish(model)
            assert len(traffic) == previous_ops
            if rank == 0:
                print(width, "post-pool extra GiB/rank", complete/2**30, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for size,width,middle,layers,wave in ((4,2048,512,40,"wave2_122b"),(4,3072,1024,48,"wave2_122b"),
                                          (8,4096,1024,60,"wave3_397b")):
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(worker,args=(size,width,middle,layers,root/wave/"final_tree/unquant.py",tmp+"/store"),
                               nprocs=size,start_method="fork")
