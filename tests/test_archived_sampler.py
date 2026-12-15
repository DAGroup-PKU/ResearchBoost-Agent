"""Compare the archived sharded sampler on 16 CPU ranks with a dense numerical oracle."""
try:
    from pathlib import Path
    import os
    import sys
    import tempfile
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from torch.multiprocessing import start_processes

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from sharded_sampler import ShardedSamplerReference
    from sglang.kernels.ops.sampling import sharded_topk_sampler as sampler


    def check(rank, store):
        world = 16
        dist.init_process_group("gloo", rank=rank, world_size=world, init_method="file://"+store)
        try:
            class Group:
                rank_in_group = rank
                world_size = world

                def all_gather_into_tensor(self, dst, src):
                    assert src.shape == (128, 66) and src.dtype == torch.float32
                    dist.all_gather_into_tensor(dst, src.contiguous())
            for vocab in (47, 512):
                width = (vocab + world - 1) // world
                rng = torch.Generator().manual_seed(35)
                full = torch.randn(128, width*world, generator=rng).bfloat16()
                full[0] = 0
                local = full.chunk(world, dim=-1)[rank]
                ks = torch.arange(128, dtype=torch.int32) % 32 + 1
                temps = torch.linspace(0.2, 1.7, 128)
                ps = torch.linspace(0.15, 1.0, 128)
                torch.manual_seed(122)
                u = torch.rand(128)
                torch.manual_seed(122)
                with patch.object(sampler, "_get_ext", return_value=ShardedSamplerReference):
                    tok, lp = sampler.run_sharded_topk_topp_sample(local, vocab, Group(), temps, ks, ps, 32, True)
                scores = full[:, :vocab].float() / temps[:, None]
                dense = scores.log_softmax(dim=-1)
                torch.testing.assert_close(lp, dense.gather(1, tok[:, None]).flatten(), atol=2e-6, rtol=1e-5)
                for i in range(128):
                    indices = torch.argsort(scores[i], descending=True, stable=True)[:ks[i]]
                    cumulative = scores[i, indices].double().softmax(dim=0).cumsum(dim=0)
                    end = torch.searchsorted(cumulative, ps[i]).clamp(max=len(indices)-1)
                    chosen = torch.searchsorted(cumulative, u[i] * cumulative[end], right=True).clamp(max=end)
                    assert tok[i] == indices[chosen]
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            start_processes(check, args=(os.path.join(tmp, "store"),), nprocs=16, start_method="fork")
        print("Archived sampler matches dense token IDs and logprobs, 16 ranks, 256 rows.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
