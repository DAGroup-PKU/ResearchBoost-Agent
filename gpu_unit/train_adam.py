"""Measure TE precision-aware AdamW for rank-local BF16 parameter shards and decoded state dtypes."""
import json
import statistics

import torch
from transformer_engine.pytorch.optimizers import FusedAdam


def measure(sizes, grad_dtype, state_dtype, store_param_remainders):
    params = [torch.randn(n, dtype=torch.bfloat16, device="cuda").requires_grad_() for n in sizes]
    for p in params:
        p.decoupled_grad = torch.randn(p.shape, dtype=grad_dtype, device="cuda")
    opt = FusedAdam(params, lr=1e-5, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1,
                    adam_w_mode=True, exp_avg_dtype=state_dtype, exp_avg_sq_dtype=state_dtype,
                    master_weights=True, master_weight_dtype=torch.float32, use_decoupled_grad=True,
                    store_param_remainders=store_param_remainders)
    opt.step()
    state = {key: (str(v.dtype), v.numel(), v.element_size()) for key, v in opt.state[params[0]].items()
             if torch.is_tensor(v)}
    times = []
    for _ in range(11):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        opt.step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000)
    return dict(sizes=sizes, store_param_remainders=store_param_remainders, gradient_dtype=str(grad_dtype), moment_dtype=str(state_dtype), state=state,
                median_us=statistics.median(times), samples_us=times)


if __name__ == "__main__":
    torch.manual_seed(122)
    entries = []
    for grad_dtype, state_dtype in ((torch.float32, torch.float32), (torch.float32, torch.bfloat16),
                                    (torch.bfloat16, torch.bfloat16)):
        for copies in (1, 8, 32):
            sizes = [3072 * 2048] * copies + [1024 * 3072] * copies
            for remainders in (False, True):
                entries.append(measure(sizes, grad_dtype, state_dtype, remainders))
    print(json.dumps(dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(), entries=entries)))
