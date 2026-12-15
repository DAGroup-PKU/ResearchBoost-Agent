"""Compare the archived schedule's gradients and AdamW update against one serial model."""
import copy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from training_timeline import PhaseCosts, replay_pp_pair
from megatron_pipeline import run_stage
from megatron_grouped_mm import load_grouped_linear


class GroupedLinear(torch.nn.Module):
    run_archived = None
    num_gemms = 4
    fuse_wgrad_accumulation = False
    wgrad_store = None
    splits = [3, 0, 4, 9]

    def __init__(self, inputs, outputs):
        super().__init__()
        for i in range(self.num_gemms):
            self.register_parameter(f"weight{i}", torch.nn.Parameter(torch.randn(outputs, inputs) * 0.1))

    def forward(self, x):
        rows = x.flatten(0, 1)
        if self.run_archived:
            y = self.run_archived(self, rows, self.splits)
        else:
            y = torch.cat([torch.nn.functional.linear(piece, getattr(self, f"weight{i}"))
                           for i, piece in enumerate(rows.split(self.splits))])
        return y.view(*x.shape[:-1], -1)


class Stage(torch.nn.Sequential):
    recompute = False

    def forward(self, x):
        value = checkpoint(super().forward, x, use_reentrant=False) if self.recompute else super().forward(x)
        # Native Megatron sends a viewless pipeline output.
        return value.clone()


def worker(rank, world, address, schedule):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + address, rank=rank, world_size=world)
    try:
        shape, count = (16, 1, 12), 5
        def source(i):
            return torch.randn(shape, generator=torch.Generator().manual_seed(17+i)).requires_grad_()
        def loss(y, i):
            return (y - i / count).square().mean() / count

        peaks = []
        for deallocate, recompute in ((False, False), (True, False), (True, True)):
            torch.manual_seed(122)
            serial = torch.nn.Sequential(*(Stage(GroupedLinear(12, 32), torch.nn.SiLU(), GroupedLinear(32, 12))
                                            for _ in range(world)))
            stage = copy.deepcopy(serial[rank])
            grouped_path = Path(schedule).parents[1] / "extensions/torch_grouped_mm.py"
            archived = load_grouped_linear(grouped_path).run_torch_grouped_mm_linear
            stage[0].run_archived = stage[2].run_archived = archived
            stage.recompute = recompute
            stage.config = SimpleNamespace(deallocate_pipeline_outputs=deallocate)
            costs = PhaseCosts()
            events, peak, sent = run_stage(schedule, stage, count, shape, torch.float32, source, loss, phase_costs=costs)
            traces = [None] * world
            dist.all_gather_object(traces, costs.execution)
            exchanges = [entry for entry in traces[0] if "peer" in entry]
            payload = source(0).nbytes
            expected = [(payload, 0)] + [(payload, payload)] * (count - 1) + [(0, payload)]
            assert [(e["send_bytes"], e["recv_bytes"]) for e in exchanges] == expected
            def priced(tx, rx, members, wire_shape, dtype):
                assert (members, wire_shape, dtype) == ((0, 1), shape, "float32")
                return (tx + rx) / payload
            assert replay_pp_pair(traces, priced, per_pair=True) == 2 * count
            for i in range(count):
                loss(serial(source(i)), i).backward()
            for actual, expected in zip(stage.parameters(), serial[rank].parameters()):
                torch.testing.assert_close(actual.grad, expected.grad)
            for module in (stage, serial[rank]):
                torch.optim.AdamW(module.parameters(), lr=0.01).step()
            for actual, expected in zip(stage.parameters(), serial[rank].parameters()):
                torch.testing.assert_close(actual, expected)
            assert max(event[2] for event in events) == min(count, world - rank)
            assert sent == (int(rank > 0) + int(rank + 1 < world)) * count * source(0).nbytes
            peaks.append(peak)
        assert peaks[2] < peaks[1], peaks
        print(f"PP{world} stage {rank}, peak saved bytes {peaks}, sent {sent}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        mp.spawn(worker, args=(2, os.path.join(root, "store"), sys.argv[1]), nprocs=2)
