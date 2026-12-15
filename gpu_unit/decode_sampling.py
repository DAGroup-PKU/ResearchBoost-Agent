"""GPU measurements of the archived sampler boundaries for synthetic decode logits."""
import argparse
import json
import statistics
from types import SimpleNamespace

import torch
from sglang.kernels.ops.sampling import sharded_topk_sampler as sharded
from sglang.srt.layers.sampler import Sampler
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
from sglang.srt.server_args import ServerArgs


def timed(op, key, call, reset=None):
    for _ in range(3):
        if reset:
            reset()
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    times = []
    for _ in range(21):
        if reset:
            reset()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000)
    return dict(op=op, key=key, median_us=statistics.median(times), samples_us=times)


def full(directory, k, p, rows):
    args = ServerArgs(model_path=directory, device="cuda", sampling_backend="flashinfer")
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    with get_parallel().override(tp_group=SimpleNamespace(device_group=None)):
        sampler = Sampler()
    width = 248320
    src = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    logits = src.float()
    output = SimpleNamespace(next_token_logits=logits)
    def vector(value, dtype):
        return torch.full((rows,), value, dtype=dtype, device="cuda")
    info = SimpleNamespace(is_all_greedy=False, has_custom_logit_processor=False,
                           sampling_mask_batch_indices=None, sampling_support_logprobs_capture_indices=None,
                           need_top_k_sampling=True, need_top_p_sampling=True, need_min_p_sampling=False,
                           temperatures=vector(1., torch.float32).view(-1, 1), top_ks=vector(k, torch.int32),
                           top_ps=vector(p, torch.float32), grammars=None, sampling_seed=None)
    positions = vector(8191, torch.int64)
    def sample():
        return sampler(output, info, False, [], [], positions)

    expected = logits.topk(k, dim=-1).values[:, -1]
    tokens = sample()
    assert torch.all(src.gather(1, tokens.long()[:, None]).flatten() >= expected)
    return [timed("dense_sampling", [rows, width, k, p], sample, lambda: logits.copy_(src))]


def layout(rows):
    shards = 16 if rows == 128 else 8
    shard_width = 248320 // shards
    src = torch.randn(shards, rows, shard_width, device="cuda", dtype=torch.bfloat16)
    view = src.permute(1, 0, 2)
    full = view.reshape(rows, -1)
    def key(x, dtype):
        return [*x.shape, *x.stride(), str(x.dtype), str(dtype)]
    return [timed("aten.clone.default", key(view, view.dtype), lambda: view.contiguous()),
            timed("aten._to_copy.default", key(full, torch.float32), lambda: full.float())]


def split(k):
    rows, width, ranks = 128, 15520, 16
    ext = sharded._get_ext()
    src = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(rows, sharded.PACKED_ROW_WIDTH, device="cuda")
    temps = torch.ones(rows, device="cuda")
    def local():
        ext.sharded_local_softmax_topk(src, temps, packed, width, 0, k)
    local()
    gathered = packed.repeat(ranks, 1, 1)
    tokens = torch.empty(rows, dtype=torch.int64, device="cuda")
    ks = torch.full((rows,), k, dtype=torch.int32, device="cuda")
    ps = torch.full((rows,), 0.95, device="cuda")
    def merge():
        uniform = torch.rand(rows, device="cuda")
        ext.sharded_global_merge_sample(gathered, uniform, ks, ps, tokens, None, rows, ranks, k)
    return [timed("sharded_local", [rows, width, width, k], local),
            timed("sharded_merge", [rows, ranks, k], merge)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("mode", choices=["full", "split", "layout"])
    parser.add_argument("--rows", type=int, choices=(64,128))
    a = parser.parse_args()
    if a.mode == "split" and a.rows == 64:
        parser.error("Split calibration uses 128 rows on 16 ranks")
    torch.manual_seed(397)
    entries = full(a.directory, 20, 0.95, a.rows or 64) if a.mode == "full" else split(20) if a.mode == "split" else layout(a.rows or 64)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), entries=entries)))
