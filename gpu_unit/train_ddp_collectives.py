"""Time the archived DDP collective primitives using their parameter and gradient bucket views."""
import json
import os
import sys
from statistics import median

import torch
import torch.distributed as dist
from megatron.core.distributed.param_and_grad_buffer import (
    _coalescing_manager, dist_all_gather_func, dist_reduce_scatter_func,
)


def measure(group, nbytes, operation, reduction, dtype, async_op=True):
    size, rank = group.size(), group.rank()
    if nbytes % (dtype.itemsize * size):
        raise ValueError("Unpadded DDP bucket")
    buffer = torch.empty(nbytes // dtype.itemsize, dtype=dtype, device="cuda")
    shard = buffer.chunk(size)[rank]
    def launch():
        with _coalescing_manager(group, async_ops=async_op) as pending:
            if operation == "gather":
                dist_all_gather_func(buffer, shard, group=group, async_op=async_op)
            else:
                dist_reduce_scatter_func(shard, buffer, op=dist.ReduceOp.AVG if reduction == "avg" else dist.ReduceOp.SUM, group=group, async_op=async_op)
        if async_op:
            pending.wait()

    buffer.fill_(rank + 1)
    launch()
    if operation == "gather":
        assert [int(chunk[0]) for chunk in buffer.chunk(size)] == list(range(1, size + 1))
    else:
        expected = (size + 1) / 2 if reduction == "avg" else size * (size + 1) // 2
        assert float(shard[0]) == expected
    buffer.zero_()
    samples = []
    for _ in range(7):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        launch()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    timings = [None] * dist.get_world_size()
    dist.all_gather_object(timings, samples)
    return dict(op=operation, async_op=async_op, dtype=str(dtype).removeprefix("torch."), reduction=reduction, ranks=size, bytes=nbytes, median_max_rank_us=median(map(max, zip(*timings))))


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        if dist.get_world_size() != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
            raise ValueError("Expected eight ranks")
        groups = {8: dist.group.WORLD}
        for i in range(8):
            one = dist.new_group([i])
            if i == dist.get_rank():
                groups[1] = one
        with open(sys.argv[1]) as f:
            shapes = json.load(f)
        rows = []
        for size, bf16_bytes in shapes:
            rows.append(measure(groups[size], bf16_bytes, "gather", None, torch.bfloat16))
            for dtype in (torch.bfloat16, torch.float32):
                for reduction in ("sum", "avg"):
                    nbytes = (bf16_bytes // 2) * dtype.itemsize
                    for async_op in (False, True):
                        rows.append(measure(groups[size], nbytes, "reduce_scatter", reduction, dtype, async_op))
        if dist.get_rank() == 0:
            print(json.dumps(dict(device=torch.cuda.get_device_name(), ranks_per_host=8, entries=rows)), flush=True)
    finally:
        dist.destroy_process_group()
