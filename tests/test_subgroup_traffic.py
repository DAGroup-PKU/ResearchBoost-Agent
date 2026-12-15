"""Disjoint EP communicators must retain physical placement, skew and wait times."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
import emu
import emu_cpp


def check(engine):
    observed = []
    def cost(matrix, latency):
        observed.append(matrix)
        return [sum(row) + 1 for row in matrix]

    def worker():
        rank = engine.rank()
        group = [rank % 2, rank % 2 + 2]
        work = engine.dist.all_to_all([None, None], [rank + 1, 0],
                                      group=group, async_op=True)
        work.wait()
        engine.dist.barrier(group=group)

    _, profile = engine.run(worker, world_size=4, comm_us=lambda *_: 0,
                            a2a_us=cost)
    traffic = sorted([(i, j, n) for matrix in observed for i, row in enumerate(matrix)
                      for j, n in enumerate(row) if n])
    assert traffic == [(0, 0, 1), (1, 1, 2), (2, 0, 3), (3, 1, 4)], traffic
    assert profile.total == 5, profile.total


if __name__ == "__main__":
    for backend in (emu, emu_cpp):
        check(backend)
    print("Both engines preserve noncontiguous subgroup traffic and async completion.")
