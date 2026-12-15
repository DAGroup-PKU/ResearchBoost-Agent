"""Profile FLA's rank-local training recurrence on the archived SFT image."""
import json
from pathlib import Path
import statistics
import sys

import torch
from slime_plugins.models.qwen_gdn_backend import get_chunk_gated_delta_rule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from kernel_storage import record


def measure(rows):
    # These are views returned by the archived separate-projection + depthwise-convolution path.
    qkv = torch.randn(1, rows, 12288, device="cuda", dtype=torch.bfloat16)
    q,k,v = qkv.split((2048,2048,8192), dim=-1)
    ba = torch.randn(1, rows, 128, device="cuda", dtype=torch.bfloat16)
    b,a = ba.split(64, dim=-1)
    inputs = [q.reshape(1,rows,16,128), k.reshape(1,rows,16,128), v.reshape(1,rows,64,128),
              a,b,torch.randn(64,device="cuda"),torch.randn(64,device="cuda")]
    inputs = [t.detach().requires_grad_() for t in inputs]
    kernel = get_chunk_gated_delta_rule("fla")
    def call(q,k,v,a,b,A,dt):
        out,_ = kernel(q,k,v,g=a,beta=b,A_log=A,dt_bias=dt,use_qk_l2norm_in_kernel=True,
                       use_gate_in_kernel=True,use_beta_sigmoid_in_kernel=True,initial_state=None,output_final_state=False)
        return out
    out, profile = record(call, inputs)
    dy = torch.randn_like(out)
    torch.autograd.grad(out, inputs, dy)
    times = []
    for _ in range(9):
        a,b,c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        out = call(*inputs)
        b.record()
        torch.autograd.grad(out, inputs, dy)
        c.record()
        c.synchronize()
        times.append((a.elapsed_time(b)*1000,b.elapsed_time(c)*1000))
    return dict(rows=rows, storage=profile, samples_us=times,
                median_us=list(map(statistics.median,zip(*times))))


if __name__ == "__main__":
    torch.manual_seed(122)
    print(json.dumps(dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                          entries=[measure(16384)])))
