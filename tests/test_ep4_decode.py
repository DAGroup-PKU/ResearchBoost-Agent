"""Check archived primary, Ring-2 and ordinary dispatch across 48 decode layers."""
try:
    import os
    from pathlib import Path
    import sys

    import torch

    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pkg"))
    from sglang_ep4 import ArchivedEP4, assign_quarters, assign_replicated
    from sglang_decode import decode_events

    if __name__ == "__main__":
        os.environ["SGLANG_OPT_SM90_BF16_FULL_MOE"]="1"
        def logits(layer,rows,experts):
            return torch.randn(rows,experts,device="cpu",generator=torch.Generator(device="cpu").manual_seed(layer))
        small = "--35b" in sys.argv[3:]
        layers = 40 if small else 48
        for ring,rows in ((False,8),(True,8),(True,9)):
            os.environ["SGLANG_OPT_SM90_MOE_REP4"]=str(int(ring))
            n = 128 if ring else 64
            placements = [[(r*64+i)%256 for i in range(n)] for r in range(4)]
            if small and ring:
                placements = [list(range(256)) for _ in range(4)]
                os.environ["SGLANG_OPT_SM90_MOE_K34_V12_CPASYNC"]="1"
            archive = ArchivedEP4(Path(sys.argv[2])/"qwen2_moe.py",[placements]*layers)
            events = decode_events(sys.argv[1],4,rows,logits,rank=3,archived_moe=archive)
            tag = "ep4_fused" if rows==8 else "moe"
            observed = [(layer,work) for op,layer,work in events if op==tag]
            assert [layer for layer,_ in observed] == list(range(layers))
            if rows==8:
                for layer,work in observed:
                    ids = logits(layer,rows,256).bfloat16().argsort(descending=True,stable=True)[:,:8]
                    expected = assign_replicated(ids.tolist(),True) if small and ring else assign_quarters(ids.tolist(),ring)
                    assert work == expected[3]
        print(f"Primary and replicated fused branches and 9-row fallback passed all {layers} layers.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
