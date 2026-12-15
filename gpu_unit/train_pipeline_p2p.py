"""Measure the archived Megatron PP2 communicator across eight simultaneous rank pairs."""
import json
import os
import socket
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator


def measure():
    rank = dist.get_rank()
    stage, lane = divmod(rank, 8)
    hosts = [None] * dist.get_world_size()
    dist.all_gather_object(hosts, socket.gethostname())
    if len(hosts) != 16 or len(set(hosts[:8])) != 1 or len(set(hosts[8:])) != 1 or hosts[0] == hosts[8]:
        raise ValueError("Expected two distinct eight-rank hosts (use host UTS in containers)")
    for i in range(8):
        group = dist.new_group([i, i + 8])
        if lane == i:
            pair = group
    for i in range(2):
        group = dist.new_group(list(range(i * 8, (i + 1) * 8)))
        if stage == i:
            cp = group
    token_costs = []
    for op, group in (("broadcast", pair), ("all_reduce", cp)):
        token = torch.empty((), device="cuda", dtype=torch.int32)
        samples = []
        for _ in range(8):
            token.fill_(rank + 1)
            dist.barrier()
            torch.cuda.synchronize()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            if op == "broadcast":
                dist.broadcast(token, src=lane + 8, group=group)
            else:
                dist.all_reduce(token, group=group)
            end.record()
            end.synchronize()
            expected = lane + 9 if op == "broadcast" else sum(range(stage * 8 + 1, stage * 8 + 9))
            if token.item() != expected:
                raise ValueError("Incorrect native token normalization collective")
            samples.append(start.elapsed_time(end) * 1000)
        times = [None] * 16
        dist.all_gather_object(times, samples[1:])
        groups = ([i, i+8] for i in range(8)) if op == "broadcast" else (list(range(i, i+8)) for i in (0, 8))
        for members in groups:
            token_costs.append(dict(op=op, members=members, dtype="int32", nbytes=4,
                                    source=members[-1] if op == "broadcast" else None,
                                    median_max_rank_us=median(map(max, zip(*(times[i] for i in members))))))
    config = ModelParallelConfig(pipeline_model_parallel_size=2, pipeline_dtype=torch.bfloat16)
    comm = P2PCommunicator(pair, config)
    shape = (16384, 1, 3072)
    data = torch.full(shape, rank, device="cuda", dtype=config.pipeline_dtype)
    entries = []
    for forward, backward in [(True, False), (False, True), (True, True)]:
        def exchange():
            if forward and backward:
                if stage == 0:
                    return comm.send_forward_recv_backward(data, shape, False)
                return comm.send_backward_recv_forward(data, shape, False)
            if forward:
                if stage == 0:
                    return comm.send_forward(data, False)
                return comm.recv_forward(shape, False)
            if stage == 1:
                return comm.send_backward(data, False)
            return comm.recv_backward(shape, False)

        received = exchange()
        if received is not None:
            assert (received == (rank ^ 8)).all().item()
        del received
        samples = []
        for _ in range(7):
            dist.barrier()
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(5):
                exchange()
            torch.cuda.synchronize()
            samples.append((perf_counter() - start) * 1e6 / 5)
        times = [None] * 16
        dist.all_gather_object(times, samples)
        pair_times = [
            dict(members=[i, i + 8], median_max_rank_us=median(max(a, b) for a, b in zip(times[i], times[i + 8])))
            for i in range(8)
        ]
        entries.append(dict(pairs=pair_times, send_bytes=data.nbytes if forward else 0,
                            recv_bytes=data.nbytes if backward else 0,
                            median_max_rank_us=median(map(max, zip(*times)))))
    if rank == 0:
        report = dict(world=16, ranks_per_host=8, dtype="bfloat16", shape=shape,
                      batch_p2p_comm=config.batch_p2p_comm, batch_p2p_sync=config.batch_p2p_sync,
                      device=torch.cuda.get_device_name(), entries=entries, token_collectives=token_costs)
        if path := os.getenv("TL_PP_PROFILE_OUT"):
            target = Path(path)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(report))
            temp.replace(target)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        measure()
    finally:
        dist.destroy_process_group()
