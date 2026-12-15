"""8-GPU concurrent H200 micro-calibration for Megatron HybridDeviceOptimizer.

Measures real 8-worker concurrent optimizer step wall time across:
  - offload_fraction in [0.0, 0.25, 0.5, 0.75, 1.0]
  - pin_fp32_master in [False, True]
  - omp_threads in [1, 8]
  - batched_16m in [False, True]
  - optional grad_slots in [0, 3] for batched pipelines
plus full-scale (~7.63B element) validation points to confirm linear scaling
with shard element count.

Run inside the SFT container image (5c3aedd32173) on an 8-GPU H200 node.
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


DEFAULT_PAIRS_GRID = 228          # 228 * (6291456 + 3145728) = 2,151,677,952 elems (~2.15B)
DEFAULT_PAIRS_FULL = 809          # 809 * (6291456 + 3145728) = 7,634,681,856 elems (~7.63B)
EXPERT_PAIR = (6291456, 3145728)  # Qwen3.5-122B-A10B routed expert fc1 + fc2 shapes
BATCH_TARGET_NUMEL = 16 * 1024 * 1024


def _build_sizes(num_pairs):
    sizes = []
    for _ in range(num_pairs):
        sizes.extend(EXPERT_PAIR)
    return sizes


def _worker(rank, world_size, barrier, out_queue, cfg):
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    import torch
    from transformer_engine.pytorch.optimizers import FusedAdam

    torch.set_num_threads(cfg["omp_threads"])
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    fraction = float(cfg["offload_fraction"])
    pin_fp32_master = bool(cfg["pin_fp32_master"])
    batched_16m = bool(cfg["batched_16m"])
    grad_slots = int(cfg["grad_slots"])
    sizes = _build_sizes(cfg["num_pairs"])
    total_numel = sum(sizes)
    offload_threshold = total_numel * fraction

    # Allocate BF16 model shard parameters and FP32 decoupled gradients on GPU.
    gpu_params = [torch.full((n,), 0.5, dtype=torch.bfloat16, device=device) for n in sizes]
    for p in gpu_params:
        p.decoupled_grad = torch.full((p.numel(),), 0.01, dtype=torch.float32, device=device)

    cpu_masters = []
    cpu_to_gpu = {}
    gpu_masters = []
    gpu_to_orig = {}

    offloaded = 0
    for p in gpu_params:
        if offloaded < offload_threshold:
            if pin_fp32_master:
                master = torch.empty(p.shape, dtype=torch.float32, device="cpu", pin_memory=True)
                master.copy_(p.detach())
            else:
                # Reproduces Megatron's original .cpu().pin_memory().detach().clone().float()
                master = p.detach().clone().cpu().pin_memory().detach().clone().float()
            assert master.is_pinned() == pin_fp32_master, (
                f"Expected pinned={pin_fp32_master}, got {master.is_pinned()}"
            )
            cpu_masters.append(master)
            cpu_to_gpu[master] = p
            offloaded += p.numel()
        else:
            master = p.detach().clone().float()
            master.requires_grad = True
            gpu_masters.append(master)
            gpu_to_orig[master] = p

    actual_fraction = offloaded / total_numel

    # Build CPU optimizer list (per-param vs 16M-batched).
    cpu_optimizers = []
    if cpu_masters:
        if batched_16m:
            batch, batch_numel = [], 0
            for m in cpu_masters:
                batch.append(m)
                batch_numel += m.numel()
                if batch_numel >= BATCH_TARGET_NUMEL:
                    cpu_optimizers.append(
                        torch.optim.AdamW(batch, lr=1e-5, betas=(0.9, 0.98), eps=1e-8,
                                          weight_decay=0.1, fused=True)
                    )
                    batch, batch_numel = [], 0
            if batch:
                cpu_optimizers.append(
                    torch.optim.AdamW(batch, lr=1e-5, betas=(0.9, 0.98), eps=1e-8,
                                      weight_decay=0.1, fused=True)
                )
        else:
            for m in cpu_masters:
                cpu_optimizers.append(
                    torch.optim.AdamW([m], lr=1e-5, betas=(0.9, 0.98), eps=1e-8,
                                      weight_decay=0.1, fused=True)
                )

    gpu_optimizer = None
    if gpu_masters:
        gpu_optimizer = FusedAdam(
            gpu_masters,
            lr=1e-5,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=0.1,
            bias_correction=True,
            adam_w_mode=True,
        )

    d2h_stream = torch.cuda.Stream(device=device)
    h2d_stream = torch.cuda.Stream(device=device)
    grad_bufs = {}
    slots = [None] * grad_slots if grad_slots > 0 else []

    def stage_batch(opt, slot_idx):
        params = opt.param_groups[0]["params"]
        buf = None
        if slots:
            n = sum(p.numel() for p in params)
            buf = slots[slot_idx]
            if buf is None or buf.numel() < n:
                buf = torch.empty(n, dtype=torch.float32, device="cpu", pin_memory=True)
                slots[slot_idx] = buf
        start = 0
        for param in params:
            gpu_p = cpu_to_gpu[param]
            grad = gpu_p.decoupled_grad
            param.requires_grad = False
            if buf is not None:
                param.grad = buf.narrow(0, start, param.numel()).view_as(param)
                start += param.numel()
            else:
                if param not in grad_bufs:
                    grad_bufs[param] = torch.empty(
                        param.shape, dtype=torch.float32, device="cpu", pin_memory=True
                    )
                param.grad = grad_bufs[param]
            param.grad.copy_(grad, non_blocking=True)
        return d2h_stream.record_event()

    def register_hooks():
        def make_h2d_hook():
            def hook(opt, args, kwargs):
                cur = torch.cuda.current_stream(device)
                h2d_stream.wait_stream(cur)
                with torch.cuda.stream(h2d_stream):
                    for param in opt.param_groups[0]["params"]:
                        cpu_to_gpu[param].data.copy_(param.data, non_blocking=True)
                h2d_stream.record_event().wait(cur)
            return hook

        def make_gpu_copy_back_hook():
            def hook(opt, args, kwargs):
                for master in gpu_masters:
                    gpu_to_orig[master].data.copy_(master.data)
            return hook

        for opt in cpu_optimizers:
            opt.register_step_post_hook(make_h2d_hook())
        if gpu_optimizer is not None:
            gpu_optimizer.register_step_post_hook(make_gpu_copy_back_hook())

    register_hooks()

    def run_step():
        cur = torch.cuda.current_stream(device)
        if gpu_optimizer is not None:
            for master in gpu_masters:
                master.grad = gpu_to_orig[master].decoupled_grad
        d2h_stream.wait_stream(cur)
        depth = len(slots) or len(cpu_optimizers)
        d2h_events = {}
        with torch.cuda.stream(d2h_stream):
            for slot_idx, opt in enumerate(cpu_optimizers[:depth]):
                d2h_events[opt] = stage_batch(opt, slot_idx)
        if gpu_optimizer is not None:
            gpu_optimizer.step()
        for i, opt in enumerate(cpu_optimizers):
            ev = d2h_events.pop(opt, None)
            if ev is not None:
                ev.synchronize()
            opt.step()
            if slots:
                for param in opt.param_groups[0]["params"]:
                    param.grad = None
                next_idx = i + depth
                if next_idx < len(cpu_optimizers):
                    with torch.cuda.stream(d2h_stream):
                        d2h_events[cpu_optimizers[next_idx]] = stage_batch(
                            cpu_optimizers[next_idx], i % depth
                        )
        torch.cuda.synchronize(device)

    # Warmup step to initialize optimizer states, buffers, and CUDA kernels.
    run_step()
    torch.cuda.synchronize(device)
    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    samples_us = []
    for _ in range(cfg["steps"]):
        barrier.wait(timeout=300)
        t0 = time.perf_counter_ns()
        run_step()
        samples_us.append((time.perf_counter_ns() - t0) / 1e3)

    peak_extra_bytes = max(0, torch.cuda.max_memory_allocated(device) - base_alloc)
    out_queue.put(dict(
        rank=rank,
        actual_fraction=actual_fraction,
        total_numel=total_numel,
        cpu_numel=offloaded,
        gpu_numel=total_numel - offloaded,
        num_cpu_optimizers=len(cpu_optimizers),
        samples_us=samples_us,
        median_us=statistics.median(samples_us),
        base_cuda_bytes=base_alloc,
        peak_extra_cuda_bytes=peak_extra_bytes,
        device_name=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
    ))


def _worker_streamed(rank, world_size, barrier, out_queue, cfg):
    os.environ["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    import torch
    from transformer_engine.pytorch.optimizers import FusedAdam

    torch.set_num_threads(cfg["omp_threads"])
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    fraction = float(cfg["offload_fraction"])
    pin_fp32_master = bool(cfg["pin_fp32_master"])
    batched_16m = bool(cfg["batched_16m"])
    req_depth = int(cfg["streamed_depth"])
    sizes = _build_sizes(cfg["num_pairs"])
    total_numel = sum(sizes)
    offload_threshold = total_numel * fraction

    gpu_params = [torch.full((n,), 0.5, dtype=torch.bfloat16, device=device) for n in sizes]
    for p in gpu_params:
        p.decoupled_grad = torch.full((p.numel(),), 0.01, dtype=torch.float32, device=device)

    cpu_masters = []
    cpu_to_gpu = {}
    gpu_masters = []
    gpu_to_orig = {}

    offloaded = 0
    for p in gpu_params:
        if offloaded < offload_threshold:
            if pin_fp32_master:
                master = torch.empty(p.shape, dtype=torch.float32, device="cpu", pin_memory=True)
                master.copy_(p.detach())
            else:
                master = p.detach().clone().cpu().pin_memory().detach().clone().float()
            assert master.is_pinned() == pin_fp32_master, (
                f"Expected pinned={pin_fp32_master}, got {master.is_pinned()}"
            )
            cpu_masters.append(master)
            cpu_to_gpu[master] = p
            offloaded += p.numel()
        else:
            master = p.detach().clone().float()
            master.requires_grad = True
            gpu_masters.append(master)
            gpu_to_orig[master] = p

    actual_fraction = offloaded / total_numel

    batches = []
    if cpu_masters:
        if batched_16m:
            batch, batch_numel = [], 0
            for m in cpu_masters:
                batch.append(m)
                batch_numel += m.numel()
                if batch_numel >= BATCH_TARGET_NUMEL:
                    batches.append(batch)
                    batch, batch_numel = [], 0
            if batch:
                batches.append(batch)
        else:
            batches = [[m] for m in cpu_masters]

    gpu_optimizer = None
    if gpu_masters:
        gpu_optimizer = FusedAdam(
            gpu_masters,
            lr=1e-5,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=0.1,
            bias_correction=True,
            adam_w_mode=True,
        )

        def make_gpu_copy_back_hook():
            def hook(opt, args, kwargs):
                for master in gpu_masters:
                    gpu_to_orig[master].data.copy_(master.data)
            return hook

        gpu_optimizer.register_step_post_hook(make_gpu_copy_back_hook())

    h2d_stream = torch.cuda.Stream(device=device)
    d2h_stream = torch.cuda.Stream(device=device)
    host_states = {}
    group_defaults = dict(lr=1e-5, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1, fused=True)

    def stage_batch(batch, slot):
        masters, states = [], {}
        to_host, to_model = [], []
        pos = 0

        def stage_tensor(host, init=False):
            nonlocal pos
            view = slot.narrow(0, pos, host.numel()).view_as(host)
            pos += host.numel()
            if init:
                view.zero_()
            else:
                view.copy_(host, non_blocking=True)
            to_host.append((host, view))
            return view

        for idx, param in enumerate(batch):
            model = cpu_to_gpu[param]
            master = stage_tensor(param, init=False)
            masters.append(master)
            to_model.append((model, master))
            state = host_states.setdefault(param, {})
            fresh = "exp_avg" not in state
            if fresh:
                for key in ("exp_avg", "exp_avg_sq"):
                    state[key] = torch.empty_like(param, pin_memory=pin_fp32_master)
                state["step"] = torch.empty((), dtype=torch.float32, pin_memory=pin_fp32_master, device="cpu")
            step = slot[-idx - 1]
            if fresh:
                step.zero_()
            else:
                step.copy_(state["step"], non_blocking=True)
            to_host.append((state["step"], step))
            states[master] = {
                "step": step,
                "exp_avg": stage_tensor(state["exp_avg"], fresh),
                "exp_avg_sq": stage_tensor(state["exp_avg_sq"], fresh),
            }
        return dict(group_defaults, params=masters), states, to_model, to_host

    @torch.no_grad()
    def run_step():
        main = torch.cuda.current_stream(device)
        if gpu_optimizer is not None:
            for master in gpu_masters:
                master.grad = gpu_to_orig[master].decoupled_grad
        if not batches:
            if gpu_optimizer is not None:
                gpu_optimizer.step()
            torch.cuda.synchronize(device)
            return

        depth = min(len(batches), req_depth)
        slot_sizes = [0] * depth
        for i, batch in enumerate(batches):
            n = sum(p.numel() for p in batch)
            slot_sizes[i % depth] = max(slot_sizes[i % depth], 3 * n + len(batch))

        slots = [torch.empty(n, device=device, dtype=torch.float32) for n in slot_sizes]
        done = [None] * depth
        h2d_stream.wait_stream(main)
        if gpu_optimizer is not None:
            gpu_optimizer.step()

        for i, batch in enumerate(batches):
            j = i % depth
            with torch.cuda.stream(h2d_stream):
                if done[j] is not None:
                    h2d_stream.wait_event(done[j])
                group, states, model_pairs, host_pairs = stage_batch(batch, slots[j])
            main.wait_stream(h2d_stream)
            if group["params"]:
                for model, master in model_pairs:
                    master.grad = model.decoupled_grad.float()
                runner = torch.optim.AdamW([group])
                runner.state.update(states)
                runner.step()
                for model, master in model_pairs:
                    model.copy_(master)
            d2h_stream.wait_stream(main)
            with torch.cuda.stream(d2h_stream):
                for host, dev in host_pairs:
                    host.copy_(dev, non_blocking=True)
                done[j] = d2h_stream.record_event()

        d2h_stream.synchronize()
        torch.cuda.synchronize(device)

    # Warmup step allocates pinned host states and compiles/warms CUDA kernels.
    run_step()
    torch.cuda.synchronize(device)
    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    samples_us = []
    for _ in range(cfg["steps"]):
        barrier.wait(timeout=600)
        t0 = time.perf_counter_ns()
        run_step()
        samples_us.append((time.perf_counter_ns() - t0) / 1e3)

    peak_extra_bytes = max(0, torch.cuda.max_memory_allocated(device) - base_alloc)
    out_queue.put(dict(
        rank=rank,
        actual_fraction=actual_fraction,
        total_numel=total_numel,
        cpu_numel=offloaded,
        gpu_numel=total_numel - offloaded,
        num_cpu_optimizers=len(batches),
        samples_us=samples_us,
        median_us=statistics.median(samples_us),
        base_cuda_bytes=base_alloc,
        peak_extra_cuda_bytes=peak_extra_bytes,
        device_name=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
    ))


def _run_point(cfg, world_size):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(world_size)
    queue = ctx.Queue()
    target = _worker_streamed if cfg.get("mode") == "streamed" else _worker
    procs = [
        ctx.Process(target=target, args=(r, world_size, barrier, queue, cfg))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = []
    try:
        for _ in range(world_size):
            results.append(queue.get(timeout=900))
        for p in procs:
            p.join(timeout=60)
        if any(p.exitcode != 0 for p in procs):
            raise RuntimeError(f"Worker failed for {cfg}: {[p.exitcode for p in procs]}")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join()
    results.sort(key=lambda r: r["rank"])
    steps = cfg["steps"]
    step_max_us = [max(r["samples_us"][i] for r in results) for i in range(steps)]
    total_numel = results[0]["total_numel"]
    median_step_max_us = statistics.median(step_max_us)
    out = dict(
        offload_fraction=cfg["offload_fraction"],
        actual_fraction=results[0]["actual_fraction"],
        pin_fp32_master=cfg["pin_fp32_master"],
        omp_threads=cfg["omp_threads"],
        batched_16m=cfg["batched_16m"],
        grad_slots=cfg.get("grad_slots", 0),
        workers=world_size,
        num_pairs=cfg["num_pairs"],
        total_numel=total_numel,
        cpu_numel=results[0]["cpu_numel"],
        gpu_numel=results[0]["gpu_numel"],
        num_cpu_optimizers=results[0]["num_cpu_optimizers"],
        step_max_us=step_max_us,
        median_step_max_us=median_step_max_us,
        us_per_gparam=median_step_max_us * 1e9 / total_numel,
        per_rank_median_us=[r["median_us"] for r in results],
        max_peak_extra_cuda_bytes=max(r["peak_extra_cuda_bytes"] for r in results),
        device=results[0]["device_name"],
        torch=results[0]["torch_version"],
    )
    if cfg.get("mode") == "streamed":
        out["mode"] = "streamed_cuda_adam"
        out["streamed_depth"] = int(cfg["streamed_depth"])
    return out


def _run_subprocess_point(cfg, world_size):
    """Run each calibration point in a clean subprocess so pinned host memory and CUDA context fully reset."""
    cmd = [
        sys.executable,
        __file__,
        "--single-point",
        json.dumps(cfg),
        "--workers",
        str(world_size),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(cfg["omp_threads"])
    proc = subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("POINT_JSON:"):
            return json.loads(line[len("POINT_JSON:"):])
    raise RuntimeError(f"Missing POINT_JSON output for {cfg}")


def _run_streamed_calibration(args):
    entries = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        cfg = dict(
            mode="streamed",
            offload_fraction=frac,
            pin_fp32_master=True,
            omp_threads=8,
            batched_16m=True,
            streamed_depth=3,
            num_pairs=args.grid_pairs,
            steps=args.steps,
        )
        t0 = time.time()
        entry = _run_subprocess_point(cfg, args.workers)
        dt = time.time() - t0
        print(
            f"[streamed-grid] frac={frac:.2f} pin=1 depth=3 batch=1 omp=8 -> "
            f"{entry['median_step_max_us']/1000:.2f} ms ({entry['us_per_gparam']/1000:.2f} ms/Gparam) "
            f"extra_cuda={entry['max_peak_extra_cuda_bytes']/(1<<20):.1f} MiB [{dt:.1f}s]",
            file=sys.stderr,
            flush=True,
        )
        entries.append(entry)

    depth_controls = []
    for depth in (1, 2):
        for frac in (0.5, 1.0):
            cfg = dict(
                mode="streamed",
                offload_fraction=frac,
                pin_fp32_master=True,
                omp_threads=8,
                batched_16m=True,
                streamed_depth=depth,
                num_pairs=args.grid_pairs,
                steps=args.steps,
            )
            t0 = time.time()
            entry = _run_subprocess_point(cfg, args.workers)
            dt = time.time() - t0
            print(
                f"[streamed-depth] frac={frac:.2f} pin=1 depth={depth} batch=1 omp=8 -> "
                f"{entry['median_step_max_us']/1000:.2f} ms ({entry['us_per_gparam']/1000:.2f} ms/Gparam) "
                f"extra_cuda={entry['max_peak_extra_cuda_bytes']/(1<<20):.1f} MiB [{dt:.1f}s]",
                file=sys.stderr,
                flush=True,
            )
            depth_controls.append(entry)

    # Also check omp_threads=1 control at frac=1.0, depth=3 to verify host-thread invariance.
    omp_controls = []
    for omp in (1,):
        cfg = dict(
            mode="streamed",
            offload_fraction=1.0,
            pin_fp32_master=True,
            omp_threads=omp,
            batched_16m=True,
            streamed_depth=3,
            num_pairs=args.grid_pairs,
            steps=args.steps,
        )
        t0 = time.time()
        entry = _run_subprocess_point(cfg, args.workers)
        dt = time.time() - t0
        print(
            f"[streamed-omp] frac=1.00 pin=1 depth=3 batch=1 omp={omp} -> "
            f"{entry['median_step_max_us']/1000:.2f} ms ({entry['us_per_gparam']/1000:.2f} ms/Gparam) [{dt:.1f}s]",
            file=sys.stderr,
            flush=True,
        )
        omp_controls.append(entry)

    full_validation = []
    if not args.skip_full_validation:
        for frac in (0.5, 1.0):
            cfg = dict(
                mode="streamed",
                offload_fraction=frac,
                pin_fp32_master=True,
                omp_threads=8,
                batched_16m=True,
                streamed_depth=3,
                num_pairs=args.full_pairs,
                steps=args.steps,
            )
            t0 = time.time()
            entry = _run_subprocess_point(cfg, args.workers)
            dt = time.time() - t0
            print(
                f"[streamed-full-7.63B] frac={frac:.2f} pin=1 depth=3 batch=1 omp=8 -> "
                f"{entry['median_step_max_us']/1000:.2f} ms ({entry['us_per_gparam']/1000:.2f} ms/Gparam) "
                f"extra_cuda={entry['max_peak_extra_cuda_bytes']/(1<<20):.1f} MiB [{dt:.1f}s]",
                file=sys.stderr,
                flush=True,
            )
            full_validation.append(entry)

    return dict(
        device=entries[0]["device"],
        torch=entries[0]["torch"],
        workers=args.workers,
        grid_num_pairs=args.grid_pairs,
        grid_total_numel=entries[0]["total_numel"],
        expert_pair=list(EXPERT_PAIR),
        batch_target_numel=BATCH_TARGET_NUMEL,
        entries=entries,
        depth_controls=depth_controls,
        omp_controls=omp_controls,
        full_scale_validation=full_validation,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "streamed"), default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--grid-pairs", type=int, default=DEFAULT_PAIRS_GRID)
    parser.add_argument("--full-pairs", type=int, default=DEFAULT_PAIRS_FULL)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-full-validation", action="store_true")
    parser.add_argument("--single-point", type=str)
    args = parser.parse_args()

    if args.single_point:
        cfg = json.loads(args.single_point)
        res = _run_point(cfg, args.workers)
        print("POINT_JSON:" + json.dumps(res, allow_nan=False), flush=True)
        return

    if args.mode == "streamed":
        payload = _run_streamed_calibration(args)
        text = json.dumps(payload, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n")
        else:
            print(text)
        return

    grid_entries = []
    fractions = [0.0, 0.25, 0.5, 0.75, 1.0]
    for omp in (1, 8):
        for pin in (False, True):
            for batched in (False, True):
                grad_slots = 3 if batched else 0
                for frac in fractions:
                    if frac == 0.0 and not (omp == 1 and pin is False and batched is False):
                        # Fraction 0.0 is 100% GPU FusedAdam (independent of CPU settings);
                        # copy the measured GPU-only point so grid lookup is dense.
                        base = next(e for e in grid_entries if e["offload_fraction"] == 0.0)
                        entry = dict(base, pin_fp32_master=pin, omp_threads=omp,
                                     batched_16m=batched, grad_slots=grad_slots,
                                     shared_gpu_only_measurement=True)
                        grid_entries.append(entry)
                        continue
                    cfg = dict(
                        offload_fraction=frac,
                        pin_fp32_master=pin,
                        omp_threads=omp,
                        batched_16m=batched,
                        grad_slots=grad_slots,
                        num_pairs=args.grid_pairs,
                        steps=args.steps,
                    )
                    t0 = time.time()
                    entry = _run_subprocess_point(cfg, args.workers)
                    dt = time.time() - t0
                    print(
                        f"[grid] frac={frac:.2f} pin={int(pin)} omp={omp} batch={int(batched)} "
                        f"slots={grad_slots} -> {entry['median_step_max_us']/1000:.2f} ms "
                        f"({entry['us_per_gparam']/1000:.2f} ms/Gparam) [{dt:.1f}s]",
                        file=sys.stderr,
                        flush=True,
                    )
                    grid_entries.append(entry)

    # Also measure batched_16m=True with grad_slots=0 at fraction=0.5, 1.0 (omp=8, pin=True)
    # to check whether 3-slot grad staging changes step time beyond memory savings.
    slot_controls = []
    for frac in (0.5, 1.0):
        cfg = dict(
            offload_fraction=frac,
            pin_fp32_master=True,
            omp_threads=8,
            batched_16m=True,
            grad_slots=0,
            num_pairs=args.grid_pairs,
            steps=args.steps,
        )
        entry = _run_subprocess_point(cfg, args.workers)
        print(
            f"[slot-ctrl] frac={frac:.2f} pin=1 omp=8 batch=1 slots=0 -> "
            f"{entry['median_step_max_us']/1000:.2f} ms ({entry['us_per_gparam']/1000:.2f} ms/Gparam)",
            file=sys.stderr,
            flush=True,
        )
        slot_controls.append(entry)

    # Full-scale (~7.63B element/rank) validation points to verify linear scaling.
    full_validation = []
    if not args.skip_full_validation:
        for frac, pin, omp, batched, grad_slots in (
            (1.0, False, 1, False, 0),
            (0.5, True, 8, True, 3),
            (1.0, True, 8, True, 3),
        ):
            cfg = dict(
                offload_fraction=frac,
                pin_fp32_master=pin,
                omp_threads=omp,
                batched_16m=batched,
                grad_slots=grad_slots,
                num_pairs=args.full_pairs,
                steps=3,
            )
            t0 = time.time()
            entry = _run_subprocess_point(cfg, args.workers)
            dt = time.time() - t0
            print(
                f"[full-7.63B] frac={frac:.2f} pin={int(pin)} omp={omp} batch={int(batched)} "
                f"slots={grad_slots} -> {entry['median_step_max_us']/1000:.2f} ms "
                f"({entry['us_per_gparam']/1000:.2f} ms/Gparam) [{dt:.1f}s]",
                file=sys.stderr,
                flush=True,
            )
            full_validation.append(entry)

    payload = dict(
        schema="sft_hybrid_opt_grid_v1",
        device=grid_entries[0]["device"],
        torch=grid_entries[0]["torch"],
        workers=args.workers,
        grid_num_pairs=args.grid_pairs,
        grid_total_numel=grid_entries[0]["total_numel"],
        expert_pair=list(EXPERT_PAIR),
        batch_target_numel=BATCH_TARGET_NUMEL,
        entries=grid_entries,
        slot_controls=slot_controls,
        full_scale_validation=full_validation,
    )
    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
