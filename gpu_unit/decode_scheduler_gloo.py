"""Exercise the archived empty-queue scheduler receive path on two real CPU hosts."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import zmq
from sglang.srt.managers.scheduler_components.recv_skipper import SchedulerRecvSkipper
from sglang.srt.managers.scheduler_components.request_receiver import SchedulerRequestReceiver
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import SpawnRanks, get_parallel, override_platform, publish
from sglang.srt.server_args import ServerArgs

from sglang_model_memory import qwen_groups


def measure_windows(invoke, rank):
    windows = []
    for _ in range(7):
        dist.barrier()
        start = time.perf_counter_ns()
        for _ in range(32):
            invoke()
        windows.append((time.perf_counter_ns() - start) / 32000)
    data = [None] * 16 if rank == 0 else None
    dist.gather_object(windows, data, dst=0)
    if rank == 0:
        slowest = [max(values) for values in zip(*data)]
        return dict(ranks=16, steps_per_window=32, max_rank_us_per_step=slowest,
                    median_max_rank_us_per_step=median(slowest))


def metadata_calls(dp, rank):
    from sglang.srt.managers.scheduler_components.dp_attn import MLPSyncBatchInfo

    rows = 128 // dp
    mode = ForwardMode.DECODE.value
    def sync(rows, vote, pairs):
        info = MLPSyncBatchInfo(dp, 16 // dp, 1, num_tokens=rows, num_tokens_for_logprob=rows,
                                can_run_decode_cuda_graph=vote, can_run_draft_cuda_graph=True,
                                can_run_prefill_cuda_graph=False, is_extend_in_batch=False,
                                local_can_run_tbo=False, local_forward_mode=mode, attention_pairs=pairs)
        if dp == 1:
            info.finalize_local()
        else:
            info.all_gather("cpu", get_parallel().tp_group.cpu_group)
        return info
    shard = rank // (16 // dp)
    info = sync(rows-shard, shard == 0, 1000+shard)
    if (info.global_num_tokens != [rows-i for i in range(dp)] or
            info.global_attention_pairs != list(range(1000, 1000+dp)) or
            info.can_run_decode_cuda_graph != (dp == 1)):
        raise ValueError("Native scheduler failed to propagate per-shard metadata or graph vote")
    start = rows * shard
    pairs = sum(8192-i%41 for i in range(start, start+rows))
    return lambda: sync(rows, True, pairs)


def paired_windows(receive, metadata, rank, dp, interval):
    # Keep receive and metadata samples in execution order on each actual rank.
    windows = []
    for _ in range(7):
        dist.barrier()
        steps = []
        for _ in range(32):
            before = time.perf_counter_ns()
            receive()
            middle = time.perf_counter_ns()
            metadata()
            after = time.perf_counter_ns()
            steps.append(((middle - before) / 1000, (after - middle) / 1000))
        windows.append(steps)
    ranks = [None] * 16 if rank == 0 else None
    dist.gather_object(windows, ranks, dst=0)
    if rank == 0:
        path = Path(os.environ["TL_SCHEDULER_OUTPUT"]) / f"host-dp{dp}-int{interval}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(dp=dp, interval=interval, ranks=ranks)))
        temp.replace(path)
        print(f"Measured DP{dp} interval {interval} on 16 ranks", flush=True)


def queued_arrivals(receiver, ctx, tokenizer, rank, leader, dp, interval):
    from array import array
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput, sock_send
    from sglang.srt.sampling.sampling_params import SamplingParams

    # Cover polls at window boundaries, arrivals just after a poll and a burst in one step.
    arrivals = [1, 7, 15, 16, 17, 17, 31, 32]
    # Two requests per arrival; DP partitions the same global sequence across replicas.
    ids = [i for i in range(2 * len(arrivals)) if i % dp == leader // (16 // dp)]
    submitted = [arrivals[i // 2] for i in ids]
    requests = {
        i: TokenizedGenerateReqInput(rid=str(i), input_text=None,
            input_ids=array("i", [1 + i]) * (8192 - i), input_embeds=None, mm_inputs=None,
            token_type_ids=None, sampling_params=SamplingParams(max_new_tokens=1024),
            return_logprob=False, logprob_start_len=-1, top_logprobs_num=0,
            token_ids_logprob=None, stream=False)
        for i in ids
    }
    metadata = metadata_calls(dp, rank)
    times = {"empty": [], "loaded": []}
    observed = None
    with ctx.socket(zmq.PUSH) as upstream:
        upstream.connect("inproc://tokenizer")
        for window in range(7):
            order = ("empty", "loaded") if window % 2 == 0 else ("loaded", "empty")
            for kind in order:
                dist.barrier()
                steps, seen, received = [], [], []
                for step in range(1, 33):
                    if kind == "loaded" and rank == leader and step in submitted:
                        for i, arrival in zip(ids, submitted):
                            if arrival == step:
                                sock_send(upstream, requests[i])
                        if not tokenizer.poll(1000):
                            raise RuntimeError("Synthetic request did not reach the tokenizer socket")
                    before = time.perf_counter_ns()
                    batch = receiver.recv_requests()
                    middle = time.perf_counter_ns()
                    metadata()
                    after = time.perf_counter_ns()
                    steps.append(((middle-before)/1000, (after-middle)/1000))
                    for req in batch:
                        i = int(req.rid)
                        if i not in requests or req.input_ids != requests[i].input_ids:
                            raise ValueError("Request changed or reached the wrong replica")
                        seen.append(i)
                        received.append(step)
                times[kind].append(steps)
                if kind == "empty":
                    if seen:
                        raise ValueError("Request leaked into the empty control")
                elif seen != ids or any(b < a for a, b in zip(submitted, received)):
                    raise ValueError("Scheduler dropped, duplicated or reordered a request")
                elif observed is not None and observed != received:
                    raise ValueError("Delivery cadence changed between windows")
                else:
                    observed = received
    results = [None] * 16 if rank == 0 else None
    dist.gather_object((observed, times), results, dst=0)
    if rank == 0:
        if any(r[0] != observed for r in results):
            raise ValueError("Ranks disagree about scheduler delivery")
        directory = Path(os.environ["TL_SCHEDULER_OUTPUT"])
        suffix = f"dp{dp}-int{interval}.json"
        for kind in times:
            (directory / f"{kind}-{suffix}").write_text(json.dumps(dict(dp=dp, interval=interval,
                ranks=[r[1][kind] for r in results])))
        (directory / f"arrivals-{suffix}").write_text(json.dumps(dict(dp=dp, interval=interval,
            ranks=16, arrivals=submitted, delivered=observed, global_requests=2*len(arrivals))))



def measure(dp, interval, rank, halves, quarters, metadata, paired, arrivals):
    with override_platform(is_cuda=True):
        server = ServerArgs(model_path="/model", device="cpu", tp_size=16, ep_size=16, dp_size=dp,
                            enable_dp_attention=dp > 1, enable_dp_lm_head=dp > 1, page_size=64,
                            scheduler_recv_interval=interval)
        publish(server, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank % 8))
    groups = qwen_groups(16, rank, dp)
    for group in groups.values():
        group.rank = rank
        if group.world_size == 8:
            group.cpu_group = halves[rank // 8]
        elif group.world_size == 4:
            group.cpu_group = quarters[rank // 4]
        else:
            group.cpu_group = dist.group.WORLD
    groups["tp_group"].active_ranks_cpu = torch.ones(16, dtype=torch.int32)
    with get_parallel().override(**groups), zmq.Context() as ctx, ctx.socket(zmq.PULL) as tokenizer, ctx.socket(zmq.PULL) as rpc:
        if metadata:
            result = measure_windows(metadata_calls(dp, rank), rank)
            if result:
                print(json.dumps(dict(dp=dp, stage="mlp_sync_info", **result)), flush=True)
            return
        tokenizer.bind("inproc://tokenizer")
        rpc.bind("inproc://rpc")
        mode = ForwardMode.DECODE
        batch = SimpleNamespace(forward_mode=mode, recv_skipper_forward_mode=mode)
        receiver = SchedulerRequestReceiver(recv_from_tokenizer=tokenizer, recv_from_rpc=rpc,
                recv_skipper=SchedulerRecvSkipper.maybe_create(), input_blocker=None, mm_receiver=None,
                server_args=server, model_config=SimpleNamespace(is_multimodal=False), max_recv_per_poll=-1,
                stream_output=None, get_last_batch=lambda: batch)
        leader = rank // (16 // dp) * (16 // dp)
        for step in range(1, 33):
            msg = [f"queue-{rank}"] if rank == leader else []
            expected = [f"queue-{leader}"] if step % interval == 0 else []
            if receiver.recv_requests(msg) != expected:
                raise ValueError("Request propagation disagrees with native receive cadence or DP shard")
        if arrivals:
            queued_arrivals(receiver, ctx, tokenizer, rank, leader, dp, interval)
            return
        def empty_poll():
            if receiver.recv_requests():
                raise ValueError("Unexpected request on empty queue")
        if paired:
            paired_windows(empty_poll, metadata_calls(dp, rank), rank, dp, interval)
            return
        result = measure_windows(empty_poll, rank)
        if result:
            print(json.dumps(dict(dp=dp, interval=interval, **result)), flush=True)


def worker(local, node, dp, metadata, paired, arrivals, intervals, ranks_per_node):
    os.environ["MASTER_PORT"] = str(int(os.environ["MASTER_PORT"]) + dp)
    rank = node * ranks_per_node + local
    dist.init_process_group("gloo", rank=rank, world_size=16, timeout=timedelta(seconds=75))
    try:
        halves = [dist.new_group(list(range(i, i+8)), backend="gloo") for i in (0, 8)]
        quarters = [dist.new_group(list(range(i, i+4)), backend="gloo") for i in (0, 4, 8, 12)]
        for interval in ((1,) if metadata else intervals):
            measure(dp, interval, rank, halves, quarters, metadata, paired, arrivals)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("node", type=int, choices=(0, 1))
    parser.add_argument("--dp", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2])
    parser.add_argument("--intervals", type=int, nargs="+", choices=(1, 16), default=[1, 16])
    parser.add_argument("--single-host", action="store_true", help="Spawn all 16 ranks locally on one host")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata", action="store_true")
    mode.add_argument("--paired", action="store_true")
    mode.add_argument("--arrivals", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    nprocs = 16 if args.single_host else 8
    for dp in args.dp:
        torch.multiprocessing.start_processes(
            worker,
            args=(args.node, dp, args.metadata, args.paired, args.arrivals, tuple(args.intervals), nprocs),
            nprocs=nprocs,
            start_method="fork",
        )
