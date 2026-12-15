"""Check original DDP storage aliasing and optimizer ranges for each training configuration."""
try:
    import json
    import sys
    from pathlib import Path

    import torch
    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_ddp import device_optimizer_step, hybrid_optimizer_step, optimizer_shards, resident_buffers, wrap_stage
    from megatron_training_model import build_stage


    def verify(config_dir, rank, hybrid_source=None):
        dist.init_process_group(backend="fake", store=FakeStore(), world_size=16, rank=rank)
        try:
            parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                     expert_model_parallel_size=8, create_gloo_process_groups=False)
            data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
            observed = json.loads((data / "train_ddp_resident_sm90.json").read_text())
            calibration = json.loads((data / "train_adam_sm90.json").read_text())
            for overlap in (False, True):
                model = build_stage(config_dir)
                ddp = wrap_stage(model, grad_reduce_in_fp32=not overlap, overlap_grad_reduce=overlap,
                                 overlap_param_gather=overlap)
                sizes = resident_buffers(ddp)
                buffers = [*ddp.buffers, *ddp.expert_parallel_buffers]
                assert sizes.keys() == {"parameters", "gradients"}, sizes
                dtype = torch.bfloat16 if overlap else torch.float32
                for buffer in buffers:
                    for p in buffer.params:
                        assert p.main_grad.dtype == dtype
                        assert p.main_grad.untyped_storage()._cdata == buffer.grad_data.untyped_storage()._cdata
                        assert p.untyped_storage()._cdata == buffer.param_data.untyped_storage()._cdata
                        start, end, _ = buffer.param_index_map[p]
                        assert p.storage_offset() == p.main_grad.storage_offset() == start
                        assert end - start == p.numel()
                assert sizes["gradients"] == sizes["parameters"] * (1 if overlap else 2)
                shards = optimizer_shards(ddp)
                n = sum(end - start for p, start, end in shards)
                nb = sum(len(b.buckets) for b in buffers)
                case = next((row for row in observed if row["rank"] == rank and row["overlap"] == overlap), None)
                if case:
                    assert sizes == case["buffers"] and nb == case["buckets"]
                    if overlap:
                        state, elapsed_us = device_optimizer_step(ddp, torch.bfloat16, True, calibration)
                        assert sum(state.values()) == case["optimizer_state_bytes"] and n == case["optimizer_elements"]
                        print(f"rank={rank} TE Adam predicted={elapsed_us/1000:.3f} ms, "
                              f"measured={case['optimizer_ms']:.3f} ms", flush=True)
                if hybrid_source and not overlap and rank == 0:
                    profile = json.loads((data / "hybrid_adam_sm90.json").read_text())
                    storage = {}
                    peak = {}
                    elapsed = hybrid_optimizer_step(ddp, hybrid_source, 1.0, True, profile,
                                                    storage_breakdown=storage, step_peak=peak)
                    control = json.loads((data / "train_ddp_host_sm90.json").read_text())
                    assert control["rank"] == rank and control["buffers"] == sizes
                    assert control["optimizer_elements"] == n and control["host_optimizer"]
                    assert storage["cpu"]["gradient"] == n * 4
                    assert sum(storage["cpu"].values()) - storage["cpu"]["gradient"] == control["optimizer_state_bytes"]
                    assert sum(storage["cuda"].values()) == control["allocated_after_step"] - control["allocated_after_ddp"]
                    print(json.dumps(dict(rank=rank, full_offload_live_bytes=storage, steady_update_peak=peak)), flush=True)
                    state, gpu_us = device_optimizer_step(ddp, torch.bfloat16, True, calibration)
                    mixed = json.loads((data / "train_ddp_mixed_sm90.json").read_text())
                    assert sum(state.values()) == mixed["optimizer_state_bytes"] == 6 * n
                    assert mixed["buffers"] == sizes and mixed["optimizer_elements"] == n
                    print(f"rank={rank} CPU offload predicted={elapsed / 1e6:.3f} s, "
                          f"measured={control['optimizer_ms']/1000:.3f} s; "
                          f"GPU Adam with FP32 grads predicted={gpu_us / 1000:.3f} ms, "
                          f"measured={mixed['optimizer_ms']:.3f} ms", flush=True)
                print(f"rank={rank} overlap={overlap} buckets={nb} {sizes=} optimizer_elements={n}", flush=True)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        verify(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
