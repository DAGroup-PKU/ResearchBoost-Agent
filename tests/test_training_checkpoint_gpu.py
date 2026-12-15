"""Compare the CPU-emulated checkpoint and grouped GEMMs with the archived CUDA expert block."""
try:
    from contextlib import nullcontext
    from pathlib import Path
    import sys

    import torch
    from megatron.core.extensions import torch_grouped_mm as original

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_experts import build_routed_mlp, checkpoint_device
    from megatron_grouped_mm import load_grouped_linear


    def run():
        torch.manual_seed(122)
        torch.set_num_threads(2)
        counts = torch.tensor([32, 0, 48, 16])
        x = torch.randn(96, 128).bfloat16()
        probs = torch.rand(96)
        grad = torch.randn_like(x)
        worker = load_grouped_linear(original.__file__)
        ref = build_routed_mlp(128, 64, 4, worker, "cpu")
        def execute(device, recompute):
            model = build_routed_mlp(128, 64, 4, worker if device == "cpu" else original, device, recompute)
            model.load_state_dict(ref.state_dict())
            inputs = [v.detach().to(device).requires_grad_() for v in (x, probs)]
            with checkpoint_device() if device == "cpu" else nullcontext():
                y, _ = model(inputs[0], counts, inputs[1])
                y.backward(grad.to(device))
            return [v.detach().float().cpu() for v in (y, *(p.grad for p in (*inputs, *model.parameters())))]
        baseline = execute("cuda", False)
        for device in ("cpu", "cuda"):
            for observed, expected in zip(execute(device, True), baseline):
                torch.testing.assert_close(observed, expected, atol=0.035, rtol=0.035)
        print("BF16 grouped expert activation checkpoint matched CUDA forward, input, probability and all weight gradients.")


    if __name__ == "__main__":
        run()
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
