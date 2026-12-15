"""Compare a source edit under the historical CPU forward with the original policy."""
try:
    import os
    from pathlib import Path
    import sys
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from decode_costs import kernel_lookup
    from sglang_decode import decode_events
    from sglang_ep8 import ArchivedEP8
    from sglang_route_trace import CapturedRoutes


    def compare(rank, directory, sources, chosen):
        residents = [list(range(r*64, (r+1)*64)) + [((r-1-j%7)%8)*64+j for j in range(21)] for r in range(8)]
        lookup = kernel_lookup()
        decisions = []
        for source in sources:
            archive = ArchivedEP8(source / "qwen2_moe.py", [residents]*60)
            events = decode_events(directory, 8, 8, CapturedRoutes(chosen), rank=rank, archived_moe=archive)
            launches = [event for event in events if event[0] == "ep8_fused"]
            assert [layer for _,layer,_ in launches] == list(range(60))
            costs = [lookup(*launch)[1] for launch in launches]
            assert all(us is not None and us > 0 for us in costs[:30])
            if rank == 0 and decisions:
                assert any(us is None for us in costs[30:])
            decisions.append([counts for _,_,(_,_,counts) in launches])
        for layer, ids in enumerate(chosen):
            expected = torch.bincount(ids.flatten(), minlength=512).tolist()
            # Edited source always selects the primary even though the same backups are loaded.
            assert decisions[1][layer] == {i:n for i,n in enumerate(expected[rank*64:(rank+1)*64]) if n}
        if rank == 0:
            assert decisions[0] != decisions[1]


    if __name__ == "__main__":
        os.environ["SGLANG_OPT_SM90_BF16_FULL_MOE"] = "1"
        gen = torch.Generator().manual_seed(713)
        chosen = torch.stack([torch.stack([torch.randperm(36 if layer < 30 else 64, generator=gen)[:10] for _ in range(8)])
                              for layer in range(60)])
        torch.set_num_threads(1)
        source = Path(sys.argv[2])
        with TemporaryDirectory() as temporary:
            edited = Path(temporary)
            copyfile(source / "qwen2_moe.py", edited / "qwen2_moe.py")
            header = "hopper_bf16_moe_ep8_h4096.cuh"
            code = (source / header).read_text()
            for condition, replacement in (("get_ld(own) <= get_ld(bkp)", "true"),
                                           ("get_ld(oth) + 1u < get_ld(cur)", "false")):
                assert code.count(condition) == 1
                code = code.replace(condition, replacement)
            (edited / header).write_text(code)
            torch.multiprocessing.start_processes(compare, args=(sys.argv[1], [source, edited], chosen),
                                                  nprocs=8, start_method="fork")
        print("60 layers on all eight CPU ranks honored the CUDA policy edit.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
