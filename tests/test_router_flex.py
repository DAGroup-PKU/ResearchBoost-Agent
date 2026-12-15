"""Exercise data-dependent routing through the archived Flex dispatcher and its adjoint."""
import tempfile
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_dispatch import cpu_flex_dispatch
from megatron_moe import cpu_moe
from megatron_experts import checkpoint_device
from megatron_grouped_mm import load_grouped_linear
from megatron_router import cpu_router, training_router
from routing_workload import route_digest


def worker(rank, store):
    size, experts, width, rows = 8, 256, 128, 23
    dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=size)
    try:
        ep = dist.group.WORLD
        for i in range(size):
            group = dist.new_group([i])
            if rank == i:
                tp = group
        groups = SimpleNamespace(tp=tp, cp=ep, tp_cp=ep, tp_dp_cp=ep, expt_tp=tp, ep=ep, tp_ep=ep)
        torch.manual_seed(122)
        with cpu_router(), cpu_flex_dispatch(ep, [0]*size) as cls:
            router = training_router(width, experts, 8, groups, torch.float32)
            local = experts // size
            labels = torch.arange(rank*local, (rank+1)*local)
            cfg = router.config
            cfg.moe_flex_dispatcher_backend = "deepep"
            cfg.moe_permute_fusion = True
            dp = cls(local, labels.tolist(), cfg, groups)
            torch.manual_seed(122 + rank)
            x = torch.randn(rows, 1, width, requires_grad=True)
            dy = torch.randn_like(x)
            probs, mask = router(x)
            flat, weights = dp.dispatch_preprocess(x, mask, probs)
            fingerprint = route_digest(dp._comm_manager.token_indices)
            rx, weights = dp.token_dispatch(flat, weights)
            packed, counts, weights = dp.dispatch_postprocess(rx, weights)
            expected_counts = mask.sum(0)
            dist.all_reduce(expected_counts)
            assert torch.equal(counts, expected_counts[labels])
            out = packed * (weights * (labels+1).repeat_interleave(counts.long()))[:, None]
            y = dp.combine_postprocess(dp.token_combine(dp.combine_preprocess(out)))
            expected = x * (probs @ torch.arange(1, experts+1, dtype=probs.dtype))[:, None, None]
            torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-4)
            refs = torch.autograd.grad(expected, (x, router.weight), dy, retain_graph=True)
            grads = torch.autograd.grad(y, (x, router.weight), dy)
            for a,b in zip(grads, refs):
                torch.testing.assert_close(a,b,rtol=3e-4,atol=3e-4)
            if len(sys.argv) > 1:
                grouped = load_grouped_linear(Path(sys.argv[1]) / "extensions/torch_grouped_mm.py")
                with checkpoint_device():
                    direct = cpu_moe(groups, grouped, width, 64, experts, 8, False)
                    replay = cpu_moe(groups, grouped, width, 64, experts, 8, True)
                    replay.load_state_dict(direct.state_dict())
                    ys, gradients = [], []
                    for model in (direct, replay):
                        batch = x.detach().bfloat16().requires_grad_()
                        output, bias = model(batch)
                        assert bias is None
                        output.backward(dy.bfloat16())
                        ys.append(output.detach())
                        gradients.append([v.grad for v in (batch, *model.parameters())])
                    assert replay.moe_layer_recompute and not direct.moe_layer_recompute
                    worst = 0.0
                    for a, b in zip([ys[0], *gradients[0]], [ys[1], *gradients[1]]):
                        assert a is not None and b is not None
                        err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
                        assert torch.isfinite(err) and err < 0.01, float(err)
                        worst = max(worst, float(err))
                    maximum = torch.tensor(worst)
                    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        print(f"MoELayer checkpoint max per-tensor relative L2 {maximum.item():.6g}", flush=True)
        signatures = [None] * size
        dist.all_gather_object(signatures, fingerprint)
        for match, use_catalog in [(True, False), (False, False), (True, True), (False, True)]:
            captured = []
            reference = fingerprint if match or rank != 0 else ""
            key = list(signatures)
            if not match:
                key[0] = ""
            sample = {"sample": rank}
            catalog = {tuple(key): sample} if use_catalog else None
            with cpu_router(), cpu_flex_dispatch(ep, [0]*size, calibrated_route=reference, route_costs=catalog,
                                                 record_exchange=lambda *event: captured.append(event)):
                probs, mask = router(x)
                flat, weights = dp.dispatch_preprocess(x, mask, probs)
                rx, weights = dp.token_dispatch(flat, weights)
                packed, counts, weights = dp.dispatch_postprocess(rx, weights)
                out = packed * weights[:, None]
                y = dp.combine_postprocess(dp.token_combine(dp.combine_preprocess(out)))
                torch.autograd.grad(y, (x, router.weight), dy)
            assert [event[0] for event in captured] == [
                "dispatch_forward", "combine_forward", "combine_backward", "dispatch_backward"]
            expected_match = (sample if match else None) if use_catalog else match
            assert all(event[-1] == expected_match for event in captured)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker, args=(tmp+"/store",), nprocs=8, start_method="fork")
    print("EP8 Flex routing matched dense output, expert counts, input and router gradients.")
