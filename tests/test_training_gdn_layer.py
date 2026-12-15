"""Compare the archived CP8 full GDN layer to its serial forward, including shared weight gradients."""
try:
    import os
    from pathlib import Path
    import sys
    import tempfile
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from slime_plugins.models import qwen3_5 as archive

    sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_gdn import cpu_gdn
    from megatron_cp import trace_cp_transfers


    def worker(rank,store):
        torch.set_num_threads(1)
        world = 8
        dist.init_process_group("gloo",init_method="file://"+store,rank=rank,world_size=world)
        try:
            torch.manual_seed(122)
            ends = [0,48,128]
            cfg = SimpleNamespace(hidden_size=32,linear_num_value_heads=4,linear_num_key_heads=2,
                                  linear_key_head_dim=8,linear_value_head_dim=8,linear_conv_kernel_dim=4,
                                  hidden_act="silu",rms_norm_eps=1e-6,dtype=torch.float32)
            with cpu_gdn(archive):
                model = archive.Qwen3_5GatedDeltaNet(cfg,0)
                x = torch.randn(1,ends[-1],32,requires_grad=True)
                dy = torch.randn_like(x)
                cu = torch.tensor(ends,dtype=torch.int32)
                out = model(x,cu)
                out.backward(dy)
                grads = [p.grad.clone() for p in model.parameters()]
                model.zero_grad()
                indices = []
                for left,right in zip(ends,ends[1:]):
                    half = (right-left)//(2*world)
                    for i in (rank,2*world-1-rank):
                        indices.extend(range(left+i*half,left+(i+1)*half))
                local = x[:,indices].transpose(0,1).detach().requires_grad_()
                packed = SimpleNamespace(cu_seqlens_q_cpu=ends,cu_seqlens_q=cu)
                with trace_cp_transfers(archive,[]):
                    y = model.forward_cp_seqcp(local,packed,dist.group.WORLD)
                    y.backward(dy[:,indices].transpose(0,1).contiguous())
                torch.testing.assert_close(y,out[:,indices].transpose(0,1),rtol=1e-4,atol=1e-5)
                torch.testing.assert_close(local.grad,x.grad[:,indices].transpose(0,1),rtol=1e-4,atol=1e-5)
                for p,ref in zip(model.parameters(),grads):
                    dist.all_reduce(p.grad)
                    torch.testing.assert_close(p.grad,ref,rtol=2e-4,atol=2e-5)
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        os.environ["SLIME_GDN_SEP_IN_PROJ"]="1"
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(worker,args=(os.path.join(tmp,"store"),),nprocs=8,start_method="fork")
        print("Archived CP8 GDN matched serial forward, input gradients and all parameter gradients.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
