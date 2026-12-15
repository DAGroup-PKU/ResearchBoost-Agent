"""Validate archived zigzag CP and its inverse/adjoint on single and packed sequences."""
try:
    import os
    from pathlib import Path
    import sys
    import tempfile
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from slime_plugins.models import qwen3_5 as archive

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_cp import trace_cp_transfers


    def worker(rank, store):
        torch.set_num_threads(1)
        world = 8
        dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=world)
        try:
            for ends, width, device in [([0, 128], 3, "cpu"), ([0, 32, 32, 112, 128], 3, "cpu"),
                                        ([0, 131024, 131072], 3072, "meta")]:
                local = ends[-1] // world
                zigzag = []
                for begin, end in zip(ends, ends[1:]):
                    half = (end-begin) // (2*world)
                    for chunk in (rank, 2*world-rank-1):
                        zigzag.extend(range(begin + chunk*half, begin + (chunk+1)*half))
                packed = SimpleNamespace(cu_seqlens_q_cpu=ends)
                schedule = archive.get_cached_thd_zz_contig_schedule(packed, world, ends[-1])
                calls = []
                if device == "cpu":
                    x = torch.tensor(zigzag).float()[:, None, None].expand(-1, 1, width).clone().requires_grad_()
                else:
                    x = torch.empty(local, 1, width, device=device, dtype=torch.bfloat16, requires_grad=True)
                with trace_cp_transfers(archive, calls):
                    y = archive.zigzag_to_contig(x, dist.group.WORLD, schedule)
                    if device == "cpu":
                        natural = torch.arange(rank*local, (rank+1)*local).float()[:, None, None].expand_as(y)
                        torch.testing.assert_close(y, natural)
                        y.backward(natural)
                        torch.testing.assert_close(x.grad, x)
                        x.grad = None
                        calls.clear()
                    z = archive.contig_to_zigzag(y, dist.group.WORLD, schedule)
                    if device == "cpu":
                        torch.testing.assert_close(z, x)
                    z.backward(torch.ones_like(z))
                    if device == "cpu":
                        torch.testing.assert_close(x.grad, torch.ones_like(x))
                if device == "meta":
                    total = torch.tensor(sum(size for _, _, size in calls))
                    dist.all_reduce(total)
                    expected = sum(hi-lo for src,lo,hi,dst,_,_ in schedule if src != dst)*width*2*4
                    assert total.item() == expected
                    if rank == 0:
                        print(f"CP8 packed 128K: {expected} BF16 payload bytes across all peers for roundtrip and adjoint")
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(worker, args=(os.path.join(tmp, "store"),), nprocs=8, start_method="fork")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
