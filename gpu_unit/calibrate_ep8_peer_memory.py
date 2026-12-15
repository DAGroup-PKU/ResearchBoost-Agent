"""Measure persistent driver memory for EP8 peer exchanges using synthetic CUDA buffers."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


def snapshot():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return total - free - torch.cuda.memory_reserved()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--mib", type=int, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--loader-buffers", action="store_true")
    parser.add_argument("--warmup-group", choices=("exchange", "separate"), default="exchange")
    parser.add_argument("--sglang", nargs=2, type=Path, metavar=("MODEL_CONFIG_DIR", "SWITCHES"))
    parser.add_argument("--resident-gib", type=int, default=0,
                        help="Keep synthetic 1 GiB allocator segments live across peer setup")
    args = parser.parse_args()
    if args.resident_gib < 0:
        parser.error("--resident-gib must be nonnegative")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    control = None
    if args.sglang:
        from decode_native_ep4 import serving_argv
        model, switches_path = args.sglang
        switches = json.loads(switches_path.read_text())
        os.environ.update(switches["environment"])
        from sglang.srt.distributed import parallel_state as ps
        from sglang.srt.distributed.bootstrap import init_parallel_runtime
        from sglang.srt.runtime_context import SpawnRanks, publish
        from sglang.srt.server_args import prepare_server_args
        server = prepare_server_args(serving_argv(model, 8, switches["server_args"]))
        publish(server, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
        init_parallel_runtime(server_args=server, device="cuda", dist_port=int(os.environ["MASTER_PORT"]) + 1)
        group = ps.get_moe_ep_group().device_group
        control = ps.get_world_group().cpu_group
    else:
        dist.init_process_group("gloo")
        group = dist.new_group(backend="nccl")
    try:
        if dist.get_world_size() != 8:
            raise ValueError("Expected eight local devices")
        resident = [torch.empty(2**30, device="cuda", dtype=torch.uint8) for _ in range(args.resident_gib)]
        if args.loader_buffers:
            if args.mib != 48:
                raise ValueError("The native W13 exchange uses three 16 MiB expert slices")
            weights = torch.full((64, 2048, 4096), rank, dtype=torch.bfloat16, device="cuda")
            backup = weights.new_empty((21, 2048, 4096))
        else:
            data = torch.full((args.mib * 2**19,), rank, dtype=torch.bfloat16, device="cuda")
            recv = torch.empty_like(data)
        # Warm up a collective communicator before the first batch, like the serving job.
        if not args.sglang:
            scalar = torch.ones(1, device="cuda")
            warmup_group = group if args.warmup_group == "exchange" else dist.new_group(backend="nccl")
            dist.all_reduce(scalar, group=warmup_group)
            assert scalar.item() == 8
        records = []
        distances = list(range(1, 8))
        if args.reverse:
            distances.reverse()
        for cycle in range(2):
            for d in distances:
                src, dst = (rank-d) % 8, (rank+d) % 8
                if args.loader_buffers:
                    indices = torch.arange(d - 1, 21, 7, device="cuda")
                    data = weights.index_select(0, indices).contiguous()
                    recv = torch.empty_like(data)
                dist.barrier(group=control)
                before = snapshot()
                ops = [dist.P2POp(dist.isend, data, dst, group), dist.P2POp(dist.irecv, recv, src, group)]
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
                after = snapshot()
                if recv.flatten()[0].item() != src or recv.flatten()[-1].item() != src:
                    raise ValueError("Incorrect peer delivery")
                if args.loader_buffers:
                    backup.index_copy_(0, indices, recv)
                    del data, recv, indices
                records.append(dict(cycle=cycle, src=src, dst=dst, delta_bytes=after-before))
        rows = [None] * 8 if rank == 0 else None
        dist.gather_object(records, rows, dst=0, group=control)
        if rank == 0:
            args.out.write_text(json.dumps(dict(buffer_mib=args.mib, resident_gib=len(resident), reverse=args.reverse, ranks=rows,
                                                loader_buffers=args.loader_buffers, warmup_group="sglang_bootstrap" if args.sglang else args.warmup_group)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
