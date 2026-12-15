"""Time the archived worker's rank-local BF16 expert core with synthetic post-dispatch routes."""
import argparse
import json
from pathlib import Path
import itertools
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_model_memory import build_qwen_moe, qwen_groups
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
from sglang.srt.server_args import ServerArgs


@torch.inference_mode()
def measure(directory, rows, ranks, extra, fractions, active_limits, seed, active_grid=False):
    args = ServerArgs(model_path=directory, device="cuda", tp_size=ranks, ep_size=ranks,
                      ep_num_redundant_experts=extra, page_size=64)
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    cfg = ModelConfig.from_server_args(args)
    groups = qwen_groups(ranks, 0)
    with get_parallel().override(**groups):
        model = build_qwen_moe(cfg.hf_config, ranks, groups=groups)
        core = model.model.layers[0].mlp.experts.to_empty(device="cuda")
        w13, w2 = core.w13_weight, core.w2_weight
        slots, doubled, width = w13.shape
        w13.normal_(std=width ** -0.5)
        w2.normal_(std=(doubled // 2) ** -0.5)
        verify_w13 = w13[:2].cpu().float()
        verify_w2 = w2[:2].cpu().float()
        core.quant_method.process_weights_after_loading(core)
        topk = cfg.hf_text_config.num_experts_per_tok
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
        weights = torch.rand(rows, topk, device="cuda").softmax(-1)
        def inputs(ids):
            return StandardDispatchOutput(x.clone(), None, StandardTopKOutput(weights, ids, None))

        ids = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
        ids[::2, 0] = 0
        ids[1::3, 1] = 1
        host_x = x.cpu().float()
        expected = torch.zeros_like(host_x)
        for expert in range(2):
            row, lane = (ids.cpu() == expert).nonzero(as_tuple=True)
            gate, up = F.linear(host_x[row], verify_w13[expert]).chunk(2, dim=-1)
            result = F.linear(F.silu(gate) * up, verify_w2[expert])
            expected[row] += result * weights.cpu()[row, lane, None]
        actual = core.run_moe_core(inputs(ids)).hidden_states.cpu().float()
        torch.testing.assert_close(actual, expected, atol=0.018, rtol=0.06)
        samples = []
        # The next decoder layer has different weights. Evict weight lines before each timing.
        evict = torch.empty(96 << 20, device="cuda", dtype=torch.uint8)
        def routes():
            if active_grid:
                for active in range(1 + min(slots, rows * topk)):
                    # Cover each active expert once before adding repeats. A permutation of
                    # each row's lanes preserves the unique-expert-per-token contract.
                    for dense in (False, True):
                        local = torch.randperm(slots, device="cuda")[:active]
                        lanes = min(topk, active)
                        assigned = rows * lanes if dense else active
                        ids = torch.full((rows, topk), -1, device="cuda", dtype=torch.int32)
                        if assigned:
                            indices = torch.arange(assigned, device="cuda")
                            ids[indices // lanes, indices % lanes] = local[indices % active].int()
                        yield ids.gather(1, torch.rand(rows, topk, device="cuda").argsort(dim=1))
                return
            for limit, fraction in itertools.product(sorted({min(k, slots) for k in active_limits}), fractions):
                ids = torch.rand(rows, limit, device="cuda").topk(min(limit, topk)).indices
                ids = F.pad(ids, (0, topk - ids.shape[1]), value=-1).int()
                ids.masked_fill_(torch.rand(rows, topk, device="cuda") >= fraction, -1)
                yield ids

        for ids in routes():
            hist = ids[ids >= 0].bincount(minlength=slots).tolist()
            batch = inputs(ids)
            core.run_moe_core(batch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                core.run_moe_core(batch)
            times = []
            for _ in range(15):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                batch.hidden_states.copy_(x)
                evict.fill_(1)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000)
            samples.append(dict(counts=hist, median_us=statistics.median(times), samples_us=times))
        return dict(seed=seed, eviction_mib=96, interleaved=core.quant_method.w13_swiglu_interleaved,
                    model=Path(directory).name, rows=rows, width=width, intermediate=doubled // 2,
                    slots=slots, topk=topk, backend=str(core.quant_method.runner.runner_backend),
                    device=torch.cuda.get_device_name(), entries=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--fractions", nargs="+", type=float, default=[0., 0.0625, 0.25, 0.5, 1.])
    parser.add_argument("--active-limits", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=397)
    parser.add_argument("--active-grid", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    print(json.dumps(measure(a.directory, a.rows, a.ranks, a.extra, a.fractions, a.active_limits, a.seed, a.active_grid)))
