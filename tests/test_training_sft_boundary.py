"""Replay the fused normalization and compare whole SFT-boundary peaks with CUDA."""
try:
    import json
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from torch.distributed._tools.mem_tracker import MemTracker
    from torch.testing._internal.distributed.fake_pg import FakeStore

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_sft import emulate_rmsnorm, sparse_sft_loss
    from megatron_training_model import build_stage


    def verify(config_dir, sample):
        dist.init_process_group(backend="fake", store=FakeStore(), rank=8+sample["cp_rank"], world_size=16)
        try:
            parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                     expert_model_parallel_size=8, create_gloo_process_groups=False)
            model = build_stage(config_dir)
            norm = model.decoder.final_layernorm
            del model.decoder
            model.config.gradient_accumulation_fusion = False
            response = sample["response"]
            hidden = torch.empty(16384, 1, model.config.hidden_size, dtype=torch.bfloat16,
                                 device="meta", requires_grad=True)
            tokens = torch.empty(131072, dtype=torch.long, device="meta")
            mask = torch.ones(response, device="meta")
            args = SimpleNamespace(loss_type="sft_loss", enable_mtp_training=False, allgather_cp=False,
                                   log_probs_chunk_size=sample.get("log_probs_chunk_size", -1), rollout_temperature=1.,
                                   calculate_per_token_loss=sample.get("calculate_per_token_loss", False),
                                   recompute_loss_function=sample.get("recompute_loss_function", False))
            batch = dict(unconcat_tokens=[tokens], total_lengths=[tokens.numel()], response_lengths=[response],
                         loss_masks=[mask], rollout_mask_sums=None)
            memory = MemTracker()
            memory.track_external(model, norm, hidden, tokens, mask)
            initial = memory.get_tracker_snapshot()[hidden.device]["Total"]
            with emulate_rmsnorm(norm, sample["norm"]), memory:
                if args.calculate_per_token_loss:
                    loss, _ = sparse_sft_loss(model, norm(hidden), args, batch, microbatches=8)
                else:
                    loss = sparse_sft_loss(model, norm(hidden), args, batch)
                fw = memory.get_tracker_snapshot("peak")[hidden.device]["Total"] - initial
                loss.backward()
                bw = memory.get_tracker_snapshot("peak")[hidden.device]["Total"] - initial
            observed = sample["peak_and_time"][:2]
            assert batch["_sft_sparse_num_rows"] == sample["active_rows"]
            assert model.output_layer.weight.grad is not None and hidden.grad is not None
            print(json.dumps(dict(rank=sample["cp_rank"], estimated=[fw, bw], observed=observed)), flush=True)
            # Per-tensor allocator rounding remains visible, particularly on empty-response ranks.
            for value, actual in zip((fw, bw), observed):
                assert abs(value - actual) <= 0.01 * actual, (value, actual)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        entries = json.loads(Path(sys.argv[2]).read_text())["entries"]
        assert {r["active_rows"] for r in entries} == {0, 1536}
        for sample in entries:
            verify(sys.argv[1], sample)
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
