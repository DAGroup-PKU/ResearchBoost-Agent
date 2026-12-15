"""Time archived SGLang collective calls under CUDA graph capture on their original groups."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.server_args import ServerArgs


def measure(op, nbytes, dtype, group, launches, *, inside_graph=False):
    size = group.world_size
    elements, remainder = divmod(nbytes, dtype.itemsize)
    if remainder or elements % size:
        raise ValueError("Misaligned collective payload")
    chunk = elements // size
    x = torch.full((chunk if op == "all_gather" else elements,), group.rank_in_group + 1,
                   dtype=dtype, device="cuda")
    out = torch.empty(chunk if op == "reduce_scatter" else elements, dtype=dtype, device="cuda")

    def invoke():
        if op == "all_reduce":
            return group.all_reduce(x)
        if op == "all_gather":
            group.all_gather_into_tensor(out, x)
        elif op == "reduce_scatter":
            group.reduce_scatter_tensor(out, x)
        else:
            raise ValueError(op)
        return out

    # Verify the graph once with distinct per-rank values before the throughput measurement.
    stream = torch.cuda.Stream()
    with group.graph_capture(stream=stream):
        invoke()
        stream.synchronize()
        x.fill_(group.rank_in_group + 1)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            checked = invoke()
        g.replay()
        if op == "all_gather":
            assert all((part == i+1).all().item() for i, part in enumerate(checked.chunk(size)))
        else:
            assert (checked == sum(range(1, size+1))).all().item()
        x.zero_()
        graph = torch.cuda.CUDAGraph()
        if inside_graph:
            # Standalone graph replay includes different host submission times on the two nodes.
            # A preceding device rendezvous and local projection place both events inside the graph.
            sync_input = torch.zeros(1024, dtype=torch.bfloat16, device="cuda")
            activation = torch.ones((128, 4096), dtype=torch.bfloat16, device="cuda")
            weight = torch.ones((4096, 128), dtype=torch.bfloat16, device="cuda")
            projected = torch.empty((128, 128), dtype=torch.bfloat16, device="cuda")
            group.all_reduce(sync_input)
            torch.mm(activation, weight, out=projected)
            start, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        with torch.cuda.graph(graph, stream=stream):
            if inside_graph:
                group.all_reduce(sync_input)
                torch.mm(activation, weight, out=projected)
                start.record(stream)
            for _ in range(launches):
                invoke()
            if inside_graph:
                end.record(stream)
        graph.replay()
        stream.synchronize()
        times = []
        for _ in range(9):
            dist.barrier()
            torch.cuda.synchronize()
            if not inside_graph:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record(stream)
            graph.replay()
            if not inside_graph:
                end.record(stream)
            end.synchronize()
            times.append(1000*start.elapsed_time(end)/launches)
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("signatures", type=Path)
    parser.add_argument("dp", type=int, choices=[1, 2])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inside-graph", action="store_true")
    args = parser.parse_args()
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    world = int(os.environ["WORLD_SIZE"])
    if world not in (8, 16) or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise ValueError("Expected eight ranks per host and one or two hosts")
    server = ServerArgs(model_path=args.model_dir, device="cuda", tp_size=world, ep_size=world,
                        dp_size=args.dp, enable_dp_attention=args.dp == 2, enable_dp_lm_head=args.dp == 2,
                        nnodes=world//8, node_rank=rank//8, page_size=64)
    publish(server, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=local))
    ps.init_distributed_environment(world, rank, local_rank=local)
    ps.initialize_model_parallel()
    try:
        groups = [ps.get_tp_group(), ps.get_attn_tp_group()]
        signatures = json.loads(args.signatures.read_text())[str(args.dp)]
        geometry = sorted({(s["op"], len(s["members"]), s["nbytes"], s["dtype"]) for s in signatures})
        samples = []
        for op, width, nbytes, dtype in geometry:
            group = next(g for g in groups if g.world_size == width)
            if not any(s["op"] == op and s["members"] == group.ranks and s["nbytes"] == nbytes
                       and s["dtype"] == dtype for s in signatures):
                raise ValueError("Unobserved rank/group workload")
            for count in (1, 16):
                times = measure(op, nbytes, getattr(torch, dtype), group, count, inside_graph=args.inside_graph)
                samples.append(dict(op=op, members=group.ranks, nbytes=nbytes, dtype=dtype,
                                    launches=count, rank=rank, median_us=median(times), samples_us=times))
        records = [None]*world if rank == 0 else None
        dist.gather_object(samples, records, dst=0)
        if rank == 0:
            record = dict(dp=args.dp, inside_graph=args.inside_graph, device=torch.cuda.get_device_name(), torch=torch.__version__,
                          nccl=torch.cuda.nccl.version(), ranks=records)
            if args.out:
                tmp = args.out.with_suffix(".tmp")
                tmp.write_text(json.dumps(record))
                tmp.replace(args.out)
            else:
                print(json.dumps(record), flush=True)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()
