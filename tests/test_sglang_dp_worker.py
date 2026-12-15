"""Numerically check the archived worker across 16 CPU ranks with distinct payloads."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.multiprocessing import start_processes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_dp_worker import CollectiveClock, CpuGroup, fixed_dp_worker
from net import make


def rank_main(rank, root, store):
    world = 16
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method="file://" + store)
    try:
        for dp, hidden, dtype in [(2, 4096, torch.bfloat16), (4, 4, torch.float32)]:
            width = world // dp
            calls = []
            clock = CollectiveClock(make(8, graph=True)[0])
            def observe(op, group, nbytes):
                clock(op, group, nbytes)
                calls.append((op, dist.get_world_size(group), nbytes))
            for start in range(0, world, width):
                group = dist.new_group(list(range(start, start + width)))
                if start <= rank < start + width:
                    local_group = CpuGroup(group, observe)
            pp = SimpleNamespace(tp_rank=rank, tp_size=world, attn_cp_size=1,
                                 attn_tp_rank=rank % width, attn_dp_size=dp, attn_tp_size=width,
                                 tp_group=CpuGroup(dist.group.WORLD, observe), attn_tp_group=local_group)
            api = fixed_dp_worker(root, pp)
            batch = SimpleNamespace(dp_padding_mode=SimpleNamespace(is_max_len=lambda: True))
            indices = torch.arange(128 * hidden).reshape(128, hidden)
            expected = (((indices * 17 + indices // 7) % 37) < 9).to(dtype)
            local = expected.chunk(dp)[rank // width]
            for gather, partial in [(api.gather_partial, True), (api.gather_replicate, False)]:
                calls.clear()
                clock.elapsed_us = 0.0
                data = local.clone()
                if partial:
                    data /= width
                result = torch.empty_like(expected)
                gather(result, data, batch)
                torch.testing.assert_close(result, expected)
                combined = torch.empty_like(local)
                api.reduce_scatter(combined, result * (rank + 1))
                torch.testing.assert_close(combined, local * sum(range(1, world + 1)))
                assert calls == [("reduce_scatter", width, local.nbytes),
                                 ("all_gather", world, expected.nbytes),
                                 ("reduce_scatter", world, expected.nbytes),
                                 ("all_gather", width, local.nbytes)], calls
                assert clock.elapsed_us > 0
                if rank == 0 and dp == 2 and partial:
                    print(f"DP2 fixed-size synchronous boundary: {clock.elapsed_us:.2f} simulated us", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        start_processes(rank_main, args=(sys.argv[1], os.path.join(tmp, "store")),
                        nprocs=16, start_method="fork")
    print("16 Gloo ranks passed fixed-size DP2/DP4 partial and replicated round trips.")
