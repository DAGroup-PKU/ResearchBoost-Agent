"""Compare joint sampling distributions against FlashInfer with independent random streams."""
try:
    from pathlib import Path
    import sys

    import torch
    from flashinfer.sampling import top_k_top_p_sampling_from_probs

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from dense_sampler import joint_sample


    def check():
        torch.manual_seed(397)
        rows = 32768
        for probs, k, p in [([0.48, 0.30, 0.12, 0.10], 3, 0.75),
                            ([0.40, 0.25, 0.20, 0.15], 2, 0.9),
                            ([0.40, 0.20, 0.20, 0.20], 2, 0.95)]:
            logits = torch.tensor(probs).log().expand(rows, -1)
            expected = joint_sample(logits, torch.ones(rows), torch.full((rows,), k), torch.full((rows,), p),
                                    torch.rand(rows))
            # Give all rows distinct RNG subsequences against the same probability vector.
            gpu = top_k_top_p_sampling_from_probs(logits[:1].softmax(-1).cuda(), k, p,
                    indices=torch.zeros(rows, device="cuda", dtype=torch.int32), filter_apply_order="joint")
            a, b = [v.long().cpu().bincount(minlength=len(probs)).float() / rows for v in (expected, gpu)]
            assert torch.equal(a > 0, b > 0), (a, b)
            torch.testing.assert_close(a, b, rtol=0, atol=0.015)
            print(k, p, a.tolist(), b.tolist())


    if __name__ == "__main__":
        torch.set_num_threads(2)
        check()
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
