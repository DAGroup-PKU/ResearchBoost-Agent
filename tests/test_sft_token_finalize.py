"""Exercise token normalization over both PP stages and all eight CP ranks."""
try:
    from pathlib import Path
    import sys
    import tempfile
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_sft import finalize_token_grads
    from training_timeline import replay_training_mesh


    def worker(rank, address):
        dist.init_process_group("gloo", init_method="file://" + address, world_size=16, rank=rank)
        try:
            stage, lane = divmod(rank, 8)
            for i in range(8):
                group = dist.new_group([i, i + 8])
                if lane == i:
                    pp = group
            for i in range(2):
                group = dist.new_group(range(8*i, 8*i+8))
                if stage == i:
                    cp = group
            # Distinct lane counts detect missing SUM, and zero counts on stage 0
            # detect using the wrong broadcast source.
            for empty in (False, True):
                tokens = torch.tensor(0 if empty or stage == 0 else lane + 1, dtype=torch.int32)
                grad = torch.tensor(72.)
                events = []
                def observe(op, group, src, value):
                    members = dist.get_process_group_ranks(group)
                    assert (value.dtype, value.nbytes) == (torch.int32, 4)
                    assert (members, src) == (([lane, lane+8], lane+8) if op == "broadcast"
                                              else (list(range(stage*8, stage*8+8)), None))
                    events.append(dict(token_collective=True, op=op, members=members, source=src,
                                       nbytes=value.nbytes, dtype="int32", elapsed_us=3 if op == "broadcast" else 5))
                finalize_token_grads(SimpleNamespace(scale_gradients=grad.mul_), tokens, pp, cp, observe)
                assert [e["op"] for e in events] == ["broadcast", "all_reduce"]
                streams = [None] * 16 if rank == 0 else None
                dist.gather_object(events, streams, dst=0)
                if rank == 0:
                    assert replay_training_mesh(streams, None, None) == 8
                assert tokens.item() == (0 if empty else 36)
                assert grad.item() == (72. if empty else 2.)
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        with tempfile.TemporaryDirectory() as directory:
            mp.start_processes(worker, args=(directory + "/store",), nprocs=16, start_method="fork")
        print("PP2 x CP8 token broadcast, sum and gradient scaling matched on all 16 ranks")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
