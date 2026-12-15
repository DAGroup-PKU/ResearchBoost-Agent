"""Cross-process reference round trip with replica-local and remote routes."""
import os
import sys
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from ep_reference import ReferenceBuffer


def worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=2)
    try:
        buf = ReferenceBuffer(dist.group.WORLD, [0, 1])
        ids = torch.tensor([[0, 1], [1, 3], [-1, -1]]) if rank == 0 else torch.tensor([[2, 0]])
        weights = torch.full(ids.shape, 0.5)
        x = torch.arange(ids.size(0) * 3).reshape(-1, 3).float() + rank + 1
        counts, rdma, experts, mask, event = buf.get_dispatch_layout(ids, 4)
        rx, local, rw, counts, handle, event = buf.dispatch(
            x, topk_idx=ids, topk_weights=weights, num_tokens_per_rank=counts,
            num_tokens_per_rdma_rank=rdma, num_tokens_per_expert=experts,
            is_token_in_rank=mask, previous_event=event, expert_alignment=4)
        assert counts == [4, 4]
        y = rx * ((local + 2 * rank + 1) * rw).sum(dim=1, keepdim=True)
        out, _, event = buf.combine(y, handle, previous_event=event)
        expected = x * ((ids + 1) * weights).sum(dim=1, keepdim=True)
        torch.testing.assert_close(out, expected)
        packed, counts, handle, _, hook = buf.low_latency_dispatch(
            x, ids, 4, 4, return_recv_hook=True)
        hook()
        assert packed.shape == (2, 8, 3)
        for expert in range(2):
            packed[expert, :counts[expert]] *= 2 * rank + expert + 1
        combined, event, _ = buf.low_latency_combine(packed, ids, weights, handle)
        event.current_stream_wait()
        torch.testing.assert_close(combined, expected)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as path:
        mp.spawn(worker, args=(os.path.join(path, "init"),), nprocs=2)
    print("Two CPU worker processes matched direct weighted expert evaluation.")
