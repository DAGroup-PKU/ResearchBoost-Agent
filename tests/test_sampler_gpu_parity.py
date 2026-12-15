"""Compare both archived CUDA sampler kernels with the CPU reference on synthetic logits."""
import importlib.util
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sharded_sampler import ShardedSamplerReference


def run(path):
    spec = importlib.util.spec_from_file_location("historical_sampler", path)
    sampler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    ext = sampler._get_ext()
    rows, width, ranks, k = 128, 15520, 16, 20
    temps = torch.linspace(0.7, 1.3, rows)
    uniforms = torch.rand(rows)
    storage = torch.empty((ranks, rows, sampler.PACKED_ROW_WIDTH))
    reference = torch.empty_like(storage)
    for rank in range(ranks):
        src = torch.randn((rows, width), dtype=torch.bfloat16)
        valid = width - int(rank == ranks-1)
        packed = torch.empty_like(storage[rank], device="cuda")
        ext.sharded_local_softmax_topk(src.cuda(), temps.cuda(), packed, valid, rank*width, k)
        storage[rank] = packed.cpu()
        ShardedSamplerReference.sharded_local_softmax_topk(src, temps, reference[rank], valid, rank*width, k)
        torch.testing.assert_close(storage[rank, :, :2+k], reference[rank, :, :2+k], rtol=1e-4, atol=1e-5)
        first = 2 + sampler.MAX_SHARDED_TOP_K
        assert torch.equal(storage[rank, :, first:first+k].view(torch.int32),
                           reference[rank, :, first:first+k].view(torch.int32))
    ks = (torch.arange(rows, dtype=torch.int32) % k) + 1
    ps = torch.linspace(0.1, 1.0, rows)
    tokens = torch.empty(rows, dtype=torch.int64, device="cuda")
    lp = torch.empty(rows, device="cuda")
    ext.sharded_global_merge_sample(storage.cuda(), uniforms.cuda(), ks.cuda(), ps.cuda(), tokens, lp, rows, ranks, k)
    rt, rl = torch.empty_like(tokens, device="cpu"), torch.empty_like(lp, device="cpu")
    ShardedSamplerReference.sharded_global_merge_sample(reference, uniforms, ks, ps, rt, rl, rows, ranks, k)
    assert torch.equal(tokens.cpu(), rt)
    torch.testing.assert_close(lp.cpu(), rl, atol=1e-5, rtol=1e-4)
    print("Actual archived CUDA extension matched CPU on 128 rows and 16 vocabulary shards.")


if __name__ == "__main__":
    torch.manual_seed(35)
    torch.set_num_threads(2)
    run(sys.argv[1])
