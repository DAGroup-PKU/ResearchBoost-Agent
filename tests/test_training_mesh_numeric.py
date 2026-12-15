"""Run archived packed GDN and routed/shared MoE blocks together under PP2 x CP8/EP8."""
try:
    import json
    import os
    from pathlib import Path
    import sys
    import tempfile
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pkg'))
    from sft_execution import observe_edits, record

    edit_hits = None
    if __name__ == '__main__' and '--observe-edits' in sys.argv:
        edit_hits = observe_edits(json.loads(Path('/edits.json').read_bytes()))

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from slime_plugins.models import qwen3_5 as archive

    from megatron_dispatch import cpu_flex_dispatch
    from megatron_experts import checkpoint_device
    from megatron_gdn import cpu_gdn
    from megatron_grouped_mm import load_grouped_linear
    from megatron_moe import cpu_moe
    from megatron_pipeline import run_stage
    from megatron_router import cpu_router
    from sft_submission import apply_slime_environment, dispatch_settings
    from virtual_cuda_stream import virtual_cuda_stream


    def worker(rank, store, base, seed=122, output=None):
        dist.init_process_group("gloo", init_method="file://" + store, world_size=16, rank=rank)
        try:
            stage, shard = divmod(rank, 8)
            for i in range(2):
                group = dist.new_group(range(i*8, i*8+8))
                if i == stage:
                    ep = group
            for i in range(8):
                group = dist.new_group([i, i+8])
                if i == shard:
                    pp = group
            for i in range(16):
                group = dist.new_group([i])
                if i == rank:
                    tp = group
            groups = SimpleNamespace(tp=tp, cp=ep, tp_cp=ep, tp_dp_cp=ep, expt_tp=tp, ep=ep, tp_ep=ep)
            grouped = load_grouped_linear(base / "extensions/torch_grouped_mm.py")
            cfg = SimpleNamespace(hidden_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
                                  linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
                                  hidden_act="silu", rms_norm_eps=1e-6, dtype=torch.bfloat16)
            ends = [0, 48, 128]
            packed = SimpleNamespace(cu_seqlens_q_cpu=ends, cu_seqlens_q=torch.tensor(ends, dtype=torch.int32))
            shape = (16, 1, cfg.hidden_size)
            def source(i):
                return torch.randn(shape, generator=torch.Generator().manual_seed(128*i+shard+seed-122),
                                   dtype=torch.bfloat16, requires_grad=True)

            class Block(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gdn = archive.Qwen3_5GatedDeltaNet(cfg, stage).bfloat16()
                    settings = dispatch_settings() if os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES") else None
                    self.moe = cpu_moe(groups, grouped, cfg.hidden_size, 64, 256, 8, True,
                                       recompute_modules=settings.recompute_modules if settings else None,
                                       layer_number=2+24*stage)

                def forward(self, x):
                    x = x + self.gdn.forward_cp_seqcp(x, packed, ep)
                    y, _ = self.moe(x)
                    return x + y

            with cpu_gdn(archive), cpu_router(), cpu_flex_dispatch(ep, [0]*8), checkpoint_device(), virtual_cuda_stream(meta_mode=False):
                torch.manual_seed(seed+stage)
                block = Block()
                losses = {}
                def loss(output, microbatch):
                    value = output.float().square().mean()/3
                    losses[str(microbatch)] = value.detach().item()
                    return value
                events, peak, sent = run_stage(base/"pipeline_parallel/schedules.py", block, 3, shape,
                                              torch.bfloat16, source, loss,
                                              cp_size=8, pp_group=pp)
                assert sent == 3 * source(0).nbytes and peak > 0
                assert sum(e[0] == "backward" for e in events) == 3
                for name,p in block.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all(), name
                assert block.moe.router.weight.grad.abs().sum() > 0
                if output is not None:
                    rows = {}
                    for name, param in block.named_parameters():
                        flat = param.grad.detach().float().flatten()
                        indices = torch.linspace(0, len(flat)-1, 16).long()
                        rows[name] = [flat.square().mean().sqrt().item(), *flat[indices].tolist()]
                    record(edit_hits, output, 'numeric-coverage', rank)
                    with (output / f"numeric-{rank}.json").open("x") as stream:
                        json.dump(dict(losses=losses, gradients=rows), stream, allow_nan=False)
                if shard == 0:
                    print(f"PP stage {stage}: GDN, router, shared and routed expert gradients verified", flush=True)
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        torch.set_num_threads(1)
        apply_slime_environment()
        os.environ["SLIME_GDN_SEP_IN_PROJ"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(worker, args=(tmp+"/store", Path(sys.argv[1]),
                               int(sys.argv[2]) if len(sys.argv)>2 else 122,
                               Path(sys.argv[3]) if len(sys.argv)>3 else None), nprocs=16, start_method="fork")
        print("Numeric PP2 CP8 EP8 pipeline passed.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
