"""Compare sparse SFT at all eight CP positions against dense shifted-token cross entropy."""
try:
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.transformer_config import TransformerConfig

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_sft import sparse_sft_loss


    def check(response, chunk, per_token=False):
        size, length, width, vocab = 8, (32768 if response > 1024 else 64), 8, 43
        generator = torch.Generator().manual_seed(122)
        x = torch.randn(length, 1, width, generator=generator, requires_grad=True)
        weight = torch.randn(vocab, width, generator=generator, requires_grad=True)
        tokens = torch.randint(vocab, (length,), generator=generator)
        mask = (torch.arange(response) % 3 != 1).float()
        dense = F.cross_entropy(F.linear(x, weight)[-response-1:-1, 0], tokens[-response:], reduction="none")
        expected = (dense * mask).sum() / mask.sum()
        expected.backward()
        actual = torch.zeros_like(expected)
        dw = torch.zeros_like(weight)
        dx = torch.zeros_like(x)
        counts = []
        step_tokens = 0
        args = SimpleNamespace(allgather_cp=False, enable_mtp_training=False, loss_type="sft_loss",
                               log_probs_chunk_size=chunk, rollout_temperature=1.,
                               calculate_per_token_loss=per_token, recompute_loss_function=False)
        for rank in range(size):
            dist.init_process_group(backend="fake", store=FakeStore(), rank=rank, world_size=size)
            try:
                parallel_state.initialize_model_parallel(context_parallel_size=size, create_gloo_process_groups=False)
                cfg = TransformerConfig(num_layers=1, hidden_size=width, num_attention_heads=1,
                                        use_cpu_initialization=True, perform_initialization=False,
                                        gradient_accumulation_fusion=False)
                head = tensor_parallel.ColumnParallelLinear(width, vocab, config=cfg, init_method=cfg.init_method,
                                                            bias=False, gather_output=False)
                with torch.no_grad():
                    head.weight.copy_(weight)
                model = GPTModel.__new__(GPTModel)
                torch.nn.Module.__init__(model)
                model.config, model.output_layer = cfg, head
                model.post_process, model.share_embeddings_and_output_weights = True, False
                stride = length // (2 * size)
                parts = torch.arange(length).split(stride)
                idx = torch.cat((parts[rank], parts[-rank-1]))
                local = x.detach()[idx].requires_grad_()
                batch = dict(total_lengths=[length], response_lengths=[response], loss_masks=[mask], unconcat_tokens=[tokens], rollout_mask_sums=None)
                if per_token:
                    loss, tokens_in_rank = sparse_sft_loss(model, local, args, batch, microbatches=1)
                    step_tokens += tokens_in_rank.item()
                else:
                    loss = sparse_sft_loss(model, local, args, batch)
                loss.backward()
                counts.append(batch["_sft_sparse_num_rows"])
                actual += loss.detach()
                dw += head.weight.grad
                dx[idx] = local.grad
            finally:
                parallel_state.destroy_model_parallel()
                dist.destroy_process_group()
        if per_token:
            assert max(counts) > chunk
            assert step_tokens == size * mask.sum().item()
            actual /= step_tokens
            dw /= step_tokens
            dx /= step_tokens
        assert sum(counts) == response
        if response == 2:
            assert counts.count(0) == size-1
        for got, want in [(actual, expected), (dw, weight.grad), (dx, x.grad)]:
            torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
        print(f"CP8 response={response} chunk={chunk} active rows={counts}, loss and both gradients matched", flush=True)


    if __name__ == "__main__":
        for response, chunk in [(2, -1), (29, 3)]:
            check(response, chunk)
        check(1536, 1024, per_token=True)
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
