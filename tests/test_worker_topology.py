"""Check the PyTorch-facing rank, stream wait and traffic contracts together."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))

import torch
import torch.distributed as dist
import emu
import emu_cpp
import torch_mock


def check(engine):
    traffic = []

    def measure(matrix, latency):
        traffic.append(matrix)
        return [sum(row) for row in matrix]

    def worker():
        rank = dist.get_rank()
        assert dist.get_world_size() == 4
        assert torch.cuda.device_count() == 2
        assert torch.cuda.current_device() == rank % 2
        group = dist.new_group([rank % 2, rank % 2 + 2])
        src = torch.empty((rank + 1, 3), device="cuda", dtype=torch.float32)
        received = [rank + 1, rank + 3] if rank < 2 else [0, 0]
        out = torch.empty((sum(received), 3), device="cuda", dtype=torch.float32)
        work = dist.all_to_all_single(out, src, received, [rank + 1, 0], group, True)
        work.wait()
        dist.barrier(group=group, async_op=True).wait()

    with torch_mock.patch(emu_mod=engine, node_size=2):
        _, profile = engine.run(worker, world_size=4, comm_us=lambda *_: 0,
                                a2a_us=measure)
    assert profile.total == 48
    edges = sorted((s, d, b) for matrix in traffic for s, row in enumerate(matrix)
                   for d, b in enumerate(row) if b)
    assert edges == [(0, 0, 12), (1, 1, 24), (2, 0, 36), (3, 1, 48)]


if __name__ == "__main__":
    for backend in (emu, emu_cpp):
        check(backend)
    print("PyTorch topology and nonuniform subgroup transfers passed on both engines.")
