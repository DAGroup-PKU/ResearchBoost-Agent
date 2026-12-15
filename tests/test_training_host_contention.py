"""Replay full rank-local hybrid steps using contention costs from independent primitive runs."""
try:
    import json
    from copy import copy
    import os
    import sys
    from pathlib import Path

    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_ddp import hybrid_optimizer_step, submitted_hybrid_step, wrap_stage
    from sft_submission import apply_slime_environment, ddp_settings, dispatch_settings
    from megatron_training_model import build_stage


    def replay(config_dir, hybrid_source, rank):
        data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
        calibration = json.loads((data / "hybrid_adam_sm90.json").read_text())
        calibration["streaming"] = json.loads((data / "train_host_contention_sm90.json").read_text())
        dist.init_process_group(backend="fake", store=FakeStore(), world_size=16, rank=rank)
        try:
            parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                     expert_model_parallel_size=8, create_gloo_process_groups=False)
            if os.getenv("TRANSFER_LAW_SUBMISSION_SWITCHES"):
                apply_slime_environment()
                settings = dispatch_settings()
                red, gather, fp32 = ddp_settings()
                ddp = wrap_stage(build_stage(config_dir, num_sms=settings.moe_flex_dispatcher_num_sms),
                                 grad_reduce_in_fp32=fp32, overlap_grad_reduce=red, overlap_param_gather=gather)
                for fraction in (1., .5, 0.):
                    control = copy(settings)
                    control.optimizer_offload_fraction = fraction
                    update = submitted_hybrid_step(ddp, hybrid_source, control, data, workers=8)
                    storage = update["optimizer_live_bytes"]
                    cpu = storage["cpu"].get("exp_avg", 0)
                    gpu = storage["cuda"].get("exp_avg", 0)
                    assert cpu + gpu == 4 * update["optimizer_elements"]
                    assert bool(cpu) == (fraction > 0) and bool(gpu) == (fraction < 1)
                    assert storage["cpu"].get("gradient", 0) == cpu
                    print(json.dumps(dict(rank=rank, fraction=fraction, **update)), flush=True)
                return
            ddp = wrap_stage(build_stage(config_dir), grad_reduce_in_fp32=True, overlap_grad_reduce=False,
                             overlap_param_gather=False)
            for workers in (1, 4, 8):
                if rank < workers:
                    breakdown = {}
                    us = hybrid_optimizer_step(ddp, hybrid_source, 1.0, True, calibration, streaming_workers=workers,
                                               host_breakdown=breakdown)
                    assert min(breakdown.values()) >= -1e-6 and abs(sum(breakdown.values()) - us) < 1e-4
                    print(json.dumps(dict(rank=rank, workers=workers, predicted_ms=us/1000,
                                          host_ms={k:v/1000 for k,v in breakdown.items()})), flush=True)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        replay(sys.argv[1], sys.argv[2], int(sys.argv[3]))
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
