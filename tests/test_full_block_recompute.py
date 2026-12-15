"""Exercise the archived 122B decoder's checkpoint boundaries with numerical CPU layer bodies."""
try:
    from collections import Counter
    from contextlib import ExitStack
    from functools import partial
    import json
    import os
    from pathlib import Path
    import sys
    import tempfile
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_experts import checkpoint_device
    from megatron_training_model import build_stage


    def run(config_dir, switches, args, rank):
        switches.write_text(json.dumps(dict(environment={}, train_args=args)))
        block = build_stage(config_dir).decoder
        block.final_layernorm = None
        torch.manual_seed(397)
        x = torch.randn(8, 1, 16, requires_grad=True)
        weights = [torch.randn(16, 16).mul_(0.01).requires_grad_() for _ in block.layers]
        weight_storages = {w.untyped_storage()._cdata for w in weights}
        calls = Counter()
        retained = set()

        def body(i, hidden_states, **kwargs):
            calls[i] += 1
            update = torch.nn.functional.dropout((hidden_states @ weights[i]).tanh(), 0.1, True)
            return hidden_states + update, None

        def pack(t):
            storage = t.untyped_storage()
            if storage._cdata not in weight_storages:
                retained.add((storage._cdata, storage.nbytes()))
            return t

        with ExitStack() as stack:
            stack.enter_context(checkpoint_device())
            for i, layer in enumerate(block.layers):
                stack.enter_context(patch.object(layer, "forward", partial(body, i)))
            if rank == 8:
                block.set_input_tensor(x)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                output = block(x, attention_mask=None)
            assert list(calls.values()) == [1] * 24
            output.sum().backward()
        return [output.detach(), x.grad, *(w.grad for w in weights)], calls, sum(n for _, n in retained)


    def check(config_dir, rank):
        dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=16)
        try:
            parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                     expert_model_parallel_size=8, create_gloo_process_groups=False)
            with tempfile.TemporaryDirectory() as directory:
                switches = Path(directory) / "switches.json"
                with patch.dict(os.environ, TRANSFER_LAW_SUBMISSION_SWITCHES=str(switches)):
                    reference, counts, baseline_bytes = run(config_dir, switches, ["--recompute-granularity", "selective"], rank)
                    assert sum(counts.values()) == 24
                    for args, replay in [([], 24), (["--recompute-num-layers", "5"], 24),
                                         (["--recompute-method", "block", "--recompute-num-layers", "3"], 3)]:
                        actual, calls, retained = run(config_dir, switches, args, rank)
                        assert all(calls[i] == 1 + (i < replay) for i in range(24))
                        for got, want in zip(actual, reference, strict=True):
                            torch.testing.assert_close(got, want, rtol=0, atol=0)
                        assert retained < baseline_bytes
                        print(rank, args, sum(calls.values()), retained, baseline_bytes, flush=True)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        for rank in (0, 8):
            check(sys.argv[1], rank)
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
