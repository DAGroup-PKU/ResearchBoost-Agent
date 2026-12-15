"""Check native layer ownership and DDP storage under PP2 redistribution."""
try:
    import json
    import os
    from pathlib import Path
    import sys
    import tempfile
    from unittest.mock import patch

    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_ddp import resident_buffers, wrap_stage
    from megatron_training_model import build_stage
    from sft_submission import apply_slime_environment, ddp_settings, dispatch_settings


    def inspect_rank(config, rank):
        dist.init_process_group("fake", store=FakeStore(), world_size=16, rank=rank)
        try:
            parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                     expert_model_parallel_size=8, create_gloo_process_groups=False)
            model = build_stage(config, num_sms=dispatch_settings().moe_flex_dispatcher_num_sms)
            numbers = [layer.layer_number for layer in model.decoder.layers]
            full_attention = [layer.layer_number for layer in model.decoder.layers
                              if not hasattr(layer.self_attention, "linear_attn")]
            assert full_attention == [n for n in numbers if n % 4 == 0]
            red, gather, fp32 = ddp_settings()
            ddp = wrap_stage(model, grad_reduce_in_fp32=fp32, overlap_grad_reduce=red, overlap_param_gather=gather)
            return numbers, resident_buffers(ddp), sum(p.numel() for p in model.parameters())
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    def run(config, seed):
        original = json.loads(Path(seed).read_text())
        with tempfile.TemporaryDirectory() as tmp:
            switches = Path(tmp) / "switches.json"
            with patch.dict(os.environ, TRANSFER_LAW_SUBMISSION_SWITCHES=str(switches)):
                sizes = {}
                for flags, split in (([], 24), (["--decoder-first-pipeline-num-layers", "22"], 22),
                                     (["--decoder-last-pipeline-num-layers", "26"], 22)):
                    switches.write_text(json.dumps(dict(original, train_args=original["train_args"] + flags)))
                    apply_slime_environment()
                    a, b = (inspect_rank(config, rank) for rank in (0, 8))
                    assert a[0] == list(range(1, split + 1)) and b[0] == list(range(split + 1, 49))
                    assert a[1]["gradients"] == 2 * a[1]["parameters"]
                    assert b[1]["gradients"] == 2 * b[1]["parameters"]
                    if sizes:
                        assert a[2] + b[2] == sum(sizes[24])
                        assert a[2] < sizes[24][0] and b[2] > sizes[24][1]
                    if split in sizes:
                        assert (a[2], b[2]) == sizes[split]
                    sizes[split] = a[2], b[2]
                    print(json.dumps(dict(split=split, flags=flags, buffers=[a[1], b[1]])), flush=True)


    if __name__ == "__main__":
        run(sys.argv[1], sys.argv[2])
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
