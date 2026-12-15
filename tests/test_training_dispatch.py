"""Verify original Megatron DeepEP backward, including duplicated destinations and router gradients."""
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from deepep_validation import check_routed_values
from megatron_dispatch import training_dispatch, routed_forward


def worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + store, world_size=2, rank=rank)
    try:
        ids = torch.tensor([[0, 1], [2, 3], [1, 3]] if not rank else [[0, 3], [2, -1]])
        x = torch.randn(len(ids), 8).requires_grad_()
        probs = torch.rand(ids.shape).requires_grad_()
        target = torch.randn_like(x)
        def experts(packed, counts, weights):
            scales = torch.repeat_interleave(torch.arange(1 + 2 * rank, 3 + 2 * rank), counts.long())
            return packed * (scales * weights)[:, None], None
        with training_dispatch(dist.group.WORLD, [0, 0]) as backend:
            y = routed_forward(backend, experts, x, ids, probs, dist.group.WORLD, 4)
            y.backward(target)
            rows, experts_per_rank = 64, 16
            flat = torch.arange(rows)[:, None] + 11 * rank
            for offsets in ([0, 1, 16, 17], [1, 2, 3, 4]):
                routes = (flat + torch.tensor(offsets)) % (2 * experts_per_rank)
                def forward_policy(experts, hidden, weights):
                    return routed_forward(backend, experts, hidden, routes, weights, dist.group.WORLD, 2 * experts_per_rank)
                check_routed_values(routes, 64, 2 * experts_per_rank, dist.group.WORLD, forward_policy)
        expected = x * ((ids + 1) * probs).sum(1, keepdim=True)
        torch.testing.assert_close(y, expected)
        dx, dp = torch.autograd.grad(expected, (x, probs), target)
        torch.testing.assert_close(dx, x.grad)
        torch.testing.assert_close(dp, probs.grad)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        mp.spawn(worker, args=(os.path.join(root, "store"),), nprocs=2)
    print("Two EP ranks matched dense forward, activation gradients and router gradients.")
