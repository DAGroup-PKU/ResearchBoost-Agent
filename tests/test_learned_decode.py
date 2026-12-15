"""Verify every token lane of a learned route trace survives full-model fused CPU replay."""
try:
    import os
    from pathlib import Path
    import sys

    import torch
    import torch.multiprocessing as mp

    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pkg"))
    from sglang_decode import decode_events
    from decode_costs import kernel_lookup
    from sglang_ep4 import ArchivedEP4
    from sglang_route_trace import CapturedRoutes


    def worker(rank, selected, context, model, source):
        steps,layers,rows,topk=selected.shape
        os.environ["SGLANG_OPT_SM90_BF16_FULL_MOE"]="1"
        small=layers==40
        lookup=kernel_lookup()
        for backup in (False,True):
            os.environ["SGLANG_OPT_SM90_MOE_REP4"]=str(int(backup))
            os.environ["SGLANG_OPT_SM90_MOE_K34_V12_CPASYNC"]=str(int(backup and small))
            n=(256 if small else 128) if backup else 64
            residents=[list(range(256)) if n==256 else [(r*64+i)%256 for i in range(n)] for r in range(4)]
            archive=ArchivedEP4(source/"qwen2_moe.py",[residents]*layers)
            for step in range(steps):
                events=decode_events(str(model),4,rows,CapturedRoutes(selected[step]),rank=rank,
                                     sequence_lengths=[context + step + 1] * rows, archived_moe=archive)
                fused_costs=[lookup(op,name,args) for op,name,args in events if op=="ep4_geometry"]
                assert len(fused_costs)==layers
                assert all(duration is not None and duration>0 for _,duration in fused_costs)
                decisions=[(i,work) for op,i,work in events if op=="ep4_fused"]
                assert [i for i,_ in decisions]==list(range(layers))
                for i,work in decisions:
                    counts=torch.bincount(selected[step,i].flatten(),minlength=256)
                    for slot,(first,last,count) in work.items():
                        assert int(counts[residents[rank][slot]])==count and 0<=first<last<=4
        if rank==0:
            print(f"Verified primary and replicated full-model replay over {steps} steps and {layers} layers.",flush=True)


    if __name__=="__main__":
        torch.set_num_threads(1)
        trace=torch.load(sys.argv[1],weights_only=True)
        mp.start_processes(worker,args=(trace["selected"],trace["context"],Path(sys.argv[2]),Path(sys.argv[3])),nprocs=4,start_method="fork")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
