"""Check packed grouped-head forward and gradients against the historical FLA entry."""
try:
    from pathlib import Path
    import sys

    import torch
    from slime_plugins.models.qwen_gdn_backend import get_chunk_gated_delta_rule

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from training_gdn import recurrence


    def run():
        torch.set_num_threads(2)
        torch.manual_seed(122)
        ends = [0, 19, 92, 160]
        tokens, heads, groups, dim = ends[-1], 2, 4, 128
        def values(*shape):
            return torch.randn(shape).bfloat16()
        tensors = [values(1,tokens,heads,dim), values(1,tokens,heads,dim), values(1,tokens,groups,dim),
                   values(1,tokens,groups), values(1,tokens,groups), torch.randn(groups), torch.randn(groups)]
        derivative = values(*tensors[2].shape)
        def evaluate(device):
            inputs = [x.to(device).detach().requires_grad_() for x in tensors]
            q,k,v,a,b,A,dt = inputs
            if device == "cuda":
                cu = torch.tensor(ends, dtype=torch.int32)
                out, _ = get_chunk_gated_delta_rule("fla")(q,k,v,g=a,beta=b,A_log=A,dt_bias=dt,
                    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                    cu_seqlens=cu.cuda(), cu_seqlens_cpu=cu, initial_state=None, output_final_state=False)
            else:
                out = recurrence(*inputs, ends)
            out.backward(derivative.to(device))
            return [z.detach().float().cpu() for z in (out, *(p.grad for p in inputs))]
        for name, ref, actual in zip(("out","q","k","v","a","b","A_log","dt_bias"), evaluate("cpu"), evaluate("cuda")):
            rel = (actual-ref).norm() / ref.norm().clamp_min(1e-8)
            cosine = torch.nn.functional.cosine_similarity(actual.flatten(),ref.flatten(),dim=0)
            print(name, float(rel), float(cosine))
            assert rel < 0.025 and cosine > 0.999, name


    if __name__ == "__main__":
        run()
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
