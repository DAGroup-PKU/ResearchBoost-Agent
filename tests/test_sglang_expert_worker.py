"""Run on the machine holding the original SRT source. Report aggregate counts only."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_expert_worker import ExpertWorker


def check(root):
    for ranks, experts, hidden, inter in [(4, 256, 2048, 512), (4, 256, 3072, 1024),
                                         (8, 512, 4096, 1024)]:
        worker = ExpertWorker(root, ranks, nodes=1, prefer_same_node=True)
        ids = torch.arange(experts).reshape(8, -1)
        for copies in (1, ranks):
            # Fixture labels each physical slot with its logical expert.
            mapping = torch.arange(experts * copies).reshape(copies, experts).T[None]
            local = experts * copies // ranks
            layer = worker.layer_weights(local, hidden, inter)
            registered = sum(p.numel() * p.element_size() for p in layer.parameters())
            assert registered == local * hidden * inter * 6
            for rank in range(ranks):
                table = worker.rank_map(mapping, ranks, experts * copies, rank)
                info = SimpleNamespace(ep_dispatch_algorithm="static",
                                       partial_logical_to_rank_dispatch_physical_map=table[0])
                physical = worker.route(ids, info)
                assert torch.equal(physical % experts, ids)
                if copies == ranks:
                    assert (physical // local == rank).all()
    print("Three synthetic scale configurations passed placement and BF16 expert byte checks.")


if __name__ == "__main__":
    check(sys.argv[1])
