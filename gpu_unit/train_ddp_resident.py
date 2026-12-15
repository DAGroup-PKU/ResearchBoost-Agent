"""Measure actual CUDA allocations for a synthetic full-size PP/EP rank; no model data is loaded."""
import argparse
import gc
import json
import os
from pathlib import Path
from collections import Counter
from statistics import median
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from transformer_engine.pytorch.optimizers import FusedAdam
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer

from sft_submission import apply_slime_environment, ddp_settings, dispatch_settings
from megatron_ddp import optimizer_shards, resident_buffers
from megatron_training_model import build_stage


def host_phases(opt, barrier):
    """Measure host time at the original Python-to-ATen boundaries during one full update."""
    elapsed = Counter()
    calls = Counter()
    def measure_call(name, function, *args, **kwargs):
        start = perf_counter_ns()
        result = function(*args, **kwargs)
        elapsed[name] += perf_counter_ns() - start
        calls[name] += 1
        return result
    copy_tensor = torch.Tensor.copy_
    adam = torch._fused_adamw_
    sync_event = torch.cuda.Event.synchronize
    def copy(target, source, *args, **kwargs):
        direction = f"{source.device.type}_to_{target.device.type}"
        return measure_call(direction, copy_tensor, target, source, *args, **kwargs)
    def update(*args, **kwargs):
        return measure_call("adam", adam, *args, **kwargs)
    def sync(event):
        return measure_call("event_wait", sync_event, event)
    torch.cuda.synchronize()
    with patch.object(torch.Tensor, "copy_", copy), patch.object(torch, "_fused_adamw_", update), \
            patch.object(torch.cuda.Event, "synchronize", sync):
        if barrier is not None:
            barrier.wait(timeout=300)
        start = perf_counter_ns()
        opt.step()
        torch.cuda.synchronize()
        wall_ms = (perf_counter_ns() - start) / 1e6
    pages = Counter()
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        fields = line.split()
        if any(field.startswith("anon=") for field in fields):
            for field in fields:
                node, _, value = field.partition("=")
                if node.startswith("N") and node[1:].isdigit():
                    pages[node] += int(value)
    return dict(wall_ms=wall_ms, calls=dict(calls), milliseconds={k: v/1e6 for k,v in elapsed.items()},
                anon_pages=dict(pages), affinity=sorted(os.sched_getaffinity(0)))


def measure(config_dir, rank, overlap, host_optimizer=False, profile=False, device_optimizer=False, barrier=None, phase_timing=False):
    dist.init_process_group(backend="fake", store=FakeStore(), world_size=16, rank=rank)
    try:
        parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                 expert_model_parallel_size=8, create_gloo_process_groups=False)
        apply_slime_environment()
        settings = dispatch_settings()
        model = build_stage(config_dir, num_sms=settings.moe_flex_dispatcher_num_sms)
        # Preserve the parameter objects and their Megatron parallel-layout attributes.
        for p in model.parameters():
            actual = torch.nn.Parameter(torch.zeros_like(p, device="cuda"), requires_grad=p.requires_grad)
            actual.__dict__.update(p.__dict__)
            torch.utils.swap_tensors(p, actual)
        del actual
        overlap, gather_overlap, fp32_grad = ddp_settings(overlap)
        config = DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=fp32_grad,
                                               overlap_grad_reduce=overlap, overlap_param_gather=gather_overlap)
        ddp = DistributedDataParallel(model.config, config, model)
        gc.collect()
        torch.cuda.synchronize()
        sizes = resident_buffers(ddp)
        record = dict(device=torch.cuda.get_device_name(), rank=rank, overlap=overlap, buffers=sizes,
                      overlap_param_gather=gather_overlap, grad_reduce_in_fp32=fp32_grad,
                      layer_numbers=[layer.layer_number for layer in model.decoder.layers],
                      allocated_after_ddp=torch.cuda.memory_allocated(),
                      buckets=sum(len(b.buckets) for b in [*ddp.buffers, *ddp.expert_parallel_buffers]))
        if os.getenv("TRANSFER_LAW_SUBMISSION_SWITCHES") and settings.calculate_per_token_loss:
            buffers = [g for b in (*ddp.buffers, *ddp.expert_parallel_buffers)
                       for g in (b.grad_data, *b.extra_main_grads)]
            tokens = torch.tensor(8, dtype=torch.int32, device="cuda")
            samples = []
            for _ in range(8):
                for b in buffers:
                    b.view(-1)[0] = 8
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                ddp.scale_gradients(1.0 / tokens.clamp_min(1))
                end.record()
                end.synchronize()
                if any(b.view(-1)[0].item() != 1 for b in buffers):
                    raise ValueError("Native gradient buffer was not scaled")
                samples.append(start.elapsed_time(end) * 1000)
            for b in buffers:
                b.zero_()
            record["normalize_gradients"] = dict(
                buffers=[[str(b.dtype).removeprefix("torch."), b.numel()] for b in buffers],
                token_dtype="int32", samples_us=samples[1:], median_us=median(samples[1:]))
        if overlap or host_optimizer or device_optimizer:
            params = []
            for p, start, end in optimizer_shards(ddp):
                shard = p.detach().view(-1)[start:end]
                shard.decoupled_grad = p.main_grad.view(-1)[start:end]
                params.append(shard)
            if host_optimizer:
                opt = HybridDeviceOptimizer(params, lr=1e-5, betas=(0.9, 0.98), weight_decay=.1,
                                            offload_fraction=settings.optimizer_offload_fraction,
                                            overlap_cpu_optimizer_d2h_h2d=(settings.overlap_cpu_optimizer_d2h_h2d
                                                if os.getenv("TRANSFER_LAW_SUBMISSION_SWITCHES") else True),
                                            pin_cpu_grads=settings.pin_cpu_grads, pin_cpu_params=settings.pin_cpu_params,
                                            param_update_in_fp32=True, cpu_optimizer_cls=torch.optim.AdamW,
                                            gpu_optimizer_cls=FusedAdam, fused=True)
            else:
                opt = FusedAdam(params, lr=1e-5, betas=(0.9, 0.98), weight_decay=.1, adam_w_mode=True,
                                exp_avg_dtype=torch.bfloat16, exp_avg_sq_dtype=torch.bfloat16,
                                master_weights=True, master_weight_dtype=torch.float32,
                                use_decoupled_grad=True, store_param_remainders=True)
            opt.step()
            torch.cuda.synchronize()
            steady_bytes = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(2 if phase_timing else 5):
                torch.cuda.synchronize()
                if barrier is not None:
                    barrier.wait(timeout=300)
                start = perf_counter()
                opt.step()
                torch.cuda.synchronize()
                times.append((perf_counter() - start) * 1000)
            record["steady_update_extra_cuda_peak"] = torch.cuda.max_memory_allocated() - steady_bytes
            if host_optimizer:
                from megatron_optimizer_worker import hybrid_storage
                record.update(offload_fraction=settings.optimizer_offload_fraction,
                              optimizer_live_bytes=hybrid_storage(opt, params))
            if phase_timing:
                record["host_phases"] = host_phases(opt, barrier)
            if profile:
                from torch.profiler import ProfilerActivity, profile as torch_profile
                with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                    opt.step()
                    torch.cuda.synchronize()
                events = sorted(trace.key_averages(), key=lambda event: event.self_cpu_time_total, reverse=True)
                record["profile"] = [dict(name=e.key, calls=e.count, cpu_us=e.self_cpu_time_total,
                                          device_us=e.self_device_time_total) for e in events[:40]]
            total = sum(v.nbytes for state in opt.state.values() for v in state.values() if torch.is_tensor(v))
            record.update(host_optimizer=host_optimizer, threads=torch.get_num_threads(), optimizer_elements=sum(p.numel() for p in params), optimizer_state_bytes=total,
                          allocated_after_step=torch.cuda.memory_allocated(), optimizer_ms=median(times),
                          optimizer_samples_ms=times)
        return record
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def concurrent_measure(local_rank, args, core_sets, barrier):
    os.sched_setaffinity(0, core_sets[local_rank])
    torch.set_num_threads(1)
    torch.cuda.set_device(local_rank)
    result = measure(args.config_dir, args.rank + local_rank, args.overlap, args.host_optimizer,
                     args.profile, args.device_optimizer, barrier, args.phase_timing)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_dir")
    parser.add_argument("rank", type=int)
    parser.add_argument("--overlap", action="store_true")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--host-optimizer", action="store_true")
    placement.add_argument("--device-optimizer", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--phase-timing", action="store_true")
    parser.add_argument("--report-oom", action="store_true")
    args = parser.parse_args()
    if args.phase_timing and not args.host_optimizer:
        parser.error("--phase-timing requires --host-optimizer")
    if args.workers == 1:
        try:
            record = measure(args.config_dir, args.rank, args.overlap, args.host_optimizer,
                             args.profile, args.device_optimizer, phase_timing=args.phase_timing)
        except torch.cuda.OutOfMemoryError:
            if not args.report_oom:
                raise
            record = dict(rank=args.rank, offload_fraction=dispatch_settings().optimizer_offload_fraction,
                          failure="out_of_memory", device=torch.cuda.get_device_name())
        print(json.dumps(record), flush=True)
    else:
        if not (1 < args.workers <= torch.cuda.device_count() and 0 <= args.rank <= 16 - args.workers):
            parser.error("Concurrent ranks must fit both the GPU allocation and logical world")
        # Keep siblings of each physical core together under the scheduler's CPU mask.
        cores = {}
        for cpu in sorted(os.sched_getaffinity(0)):
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            key = (topology / "thread_siblings_list").read_text().strip()
            cores.setdefault(key, []).append(cpu)
        physical = list(cores.values())
        if len(physical) < args.workers:
            parser.error("At least one physical core is required per worker")
        core_sets = [sum(physical[i*len(physical)//args.workers:(i+1)*len(physical)//args.workers], [])
                     for i in range(args.workers)]
        barrier = torch.multiprocessing.get_context("spawn").Barrier(args.workers)
        torch.multiprocessing.spawn(concurrent_measure, args=(args, core_sets, barrier), nprocs=args.workers)
