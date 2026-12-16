"""Price an archived optimizer's CPU execution trace without loading the submitted optimizer."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from optimizer_cost import HybridAdamCost, HybridGridCost, device_adam_us


def price_trace(trace, data, workers, expected_elements):
    record = json.loads((data / "hybrid_adam_sm90.json").read_text())
    record["streaming"] = json.loads((data / "train_host_contention_16gib_sm90.json").read_text())
    cost = HybridAdamCost(record, streaming_workers=workers)
    streams, events = {}, {}
    host = 0.
    host_elements = None
    elements = dict(cpu=0, h2d=0, d2h_fp32=0)
    for index, row in enumerate(trace):
        op, *args = row
        if op == "stream":
            stream, = args
            if type(stream) is not int or stream != len(streams):
                raise ValueError("Invalid stream creation")
            streams[stream] = 0.
        elif op == "record":
            event, stream = args
            if event != index:
                raise ValueError("Invalid event recording")
            events[event] = max(streams[stream], host)
        elif op == "wait_stream":
            stream, source = args
            streams[stream] = max(streams[stream], streams[source])
        elif op == "synchronize":
            event, = args
            host = max(host, events[event])
        elif op == "wait":
            event, stream = args
            streams[stream] = max(streams[stream], events[event])
        elif op == "host_elements":
            count, = args
            if host_elements is not None or type(count) is not int or count < 0:
                raise ValueError("Invalid host working set")
            host_elements = count
            cost.set_host_elements(count)
        elif op == "launch":
            stream, name, counts = args
            if (host_elements is None or stream not in streams or not counts
                    or any(type(n) is not int or n <= 0 for n in counts)):
                raise ValueError("Invalid optimizer launch")
            if name not in elements:
                raise ValueError("No full-offload FP32 calibration for this operation")
            elements[name] += sum(counts)
            duration = cost(name, counts)
            if name == "cpu":
                host += duration
            else:
                streams[stream] = max(streams[stream], host) + duration
                host += cost(name, counts, "host_us")
        else:
            raise ValueError("Unknown optimizer event")
    if (type(expected_elements) is not int or expected_elements < 1 or host_elements != expected_elements
            or any(n != expected_elements for n in elements.values())):
        raise ValueError("Optimizer updates and transfers must cover the independently counted shard elements")
    return max(host, *streams.values())


def _infer_streamed_depth(trace):
    """Infer pipeline slot depth from D2H event record/wait spacing in a streamed optimizer trace."""
    last_h2d_fp32_idx = -1
    for idx, row in enumerate(trace):
        if isinstance(row, (list, tuple)) and len(row) >= 3 and row[0] == "launch" and row[2] == "h2d_fp32":
            last_h2d_fp32_idx = idx
    if last_h2d_fp32_idx < 0:
        return 0
    stream_has_d2h = {}
    d2h_batches_recorded = 0
    d2h_event_index = {}
    observed_depths = []
    for idx, row in enumerate(trace):
        op = row[0]
        if op == "launch" and row[2] == "d2h_fp32":
            stream_has_d2h[row[1]] = True
        elif op == "record":
            event, stream = row[1], row[2]
            if stream_has_d2h.get(stream):
                d2h_event_index[event] = d2h_batches_recorded
                d2h_batches_recorded += 1
                stream_has_d2h[stream] = False
        elif op in ("wait", "synchronize") and idx < last_h2d_fp32_idx:
            event = row[1]
            if event in d2h_event_index:
                observed_depths.append(d2h_batches_recorded - d2h_event_index[event])
    if observed_depths:
        return max(observed_depths)
    return max(1, d2h_batches_recorded)


def verify_hybrid_trace(trace, expected_elements):
    """Validate stream/event structure and full shard element coverage across GPU + CPU/streamed updates."""
    if type(expected_elements) is not int or expected_elements < 1:
        raise ValueError("Invalid expected shard element count")
    streams, events = {}, {}
    host_elements = None
    elements = dict(cpu=0, h2d=0, h2d_fp32=0, d2h_fp32=0, cuda=0, cast=0)
    cpu_launch_counts = []
    cuda_launches = []
    first_h2d_fp32_idx = None
    last_d2h_fp32_idx = None
    max_h2d_numel = 0
    for index, row in enumerate(trace):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("Malformed optimizer trace row")
        op, *args = row
        if op == "stream":
            stream, = args
            if type(stream) is not int or stream != len(streams):
                raise ValueError("Invalid stream creation")
            streams[stream] = True
        elif op == "record":
            event, stream = args
            if event != index or stream not in streams:
                raise ValueError("Invalid event recording")
            events[event] = True
        elif op == "wait_stream":
            stream, source = args
            if stream not in streams or source not in streams:
                raise ValueError("Invalid stream wait")
        elif op == "synchronize":
            event, = args
            if event not in events:
                raise ValueError("Invalid event synchronize")
        elif op == "wait":
            event, stream = args
            if event not in events or stream not in streams:
                raise ValueError("Invalid event wait")
        elif op == "host_elements":
            count, = args
            if host_elements is not None or type(count) is not int or count < 0:
                raise ValueError("Invalid host working set")
            host_elements = count
        elif op == "launch":
            stream, name, counts = args
            if (host_elements is None or stream not in streams or not counts
                    or any(type(n) is not int or n <= 0 for n in counts)):
                raise ValueError("Invalid optimizer launch")
            if name not in elements:
                raise ValueError(f"Uncalibrated hybrid optimizer operation: {name}")
            elements[name] += sum(counts)
            if name == "cpu":
                cpu_launch_counts.append(counts)
            elif name == "cuda":
                cuda_launches.append((index, counts))
            elif name == "h2d":
                max_h2d_numel = max(max_h2d_numel, max(counts))
            elif name == "h2d_fp32" and first_h2d_fp32_idx is None:
                first_h2d_fp32_idx = index
            elif name == "d2h_fp32":
                last_d2h_fp32_idx = index
        else:
            raise ValueError("Unknown optimizer event")
    if host_elements is None or not 0 <= host_elements <= expected_elements:
        raise ValueError("Invalid host element count for optimizer trace")
    gpu_elements = expected_elements - host_elements

    classic_ok = (
        elements["d2h_fp32"] == host_elements
        and elements["cpu"] == host_elements
        and elements["cuda"] == gpu_elements
        and (elements["h2d"] + elements["h2d_fp32"] == host_elements)
        and (elements["cast"] == gpu_elements + elements["h2d_fp32"])
    )

    streamed_cuda_launch_counts = []
    if first_h2d_fp32_idx is not None and last_d2h_fp32_idx is not None:
        streamed_cuda_launch_counts = [
            counts for idx, counts in cuda_launches
            if first_h2d_fp32_idx <= idx <= last_d2h_fp32_idx
        ]
    num_streamed_params = sum(len(c) for c in streamed_cuda_launch_counts)
    streamed_cuda_elems = sum(sum(c) for c in streamed_cuda_launch_counts)
    max_step_overhead = 4 * max(num_streamed_params, 1)
    streamed_ok = (
        host_elements > 0
        and elements["cpu"] == 0
        and elements["h2d"] == 0
        and elements["cuda"] == expected_elements
        and elements["cast"] == expected_elements
        and streamed_cuda_elems == host_elements
        and 3 * host_elements <= elements["h2d_fp32"] <= 3 * host_elements + max_step_overhead
        and 3 * host_elements <= elements["d2h_fp32"] <= 3 * host_elements + max_step_overhead
    )

    if not classic_ok and not streamed_ok:
        raise ValueError("Optimizer updates and transfers must cover the independently counted shard elements")

    update_mode = "streamed_cuda_adam" if streamed_ok else "cpu_adam"
    batch_source = streamed_cuda_launch_counts if streamed_ok else cpu_launch_counts
    if batch_source:
        batch_numels = sorted(sum(c) for c in batch_source)
        observed_batched_16m = (
            any(len(c) > 1 for c in batch_source)
            and batch_numels[len(batch_numels) // 2] >= 12 * 1024 * 1024
        )
    else:
        observed_batched_16m = False
    observed_streamed_depth = _infer_streamed_depth(trace) if streamed_ok else 0
    max_streamed_batch_numel = max((sum(c) for c in streamed_cuda_launch_counts), default=0) if streamed_ok else 0

    return dict(
        host_elements=host_elements,
        gpu_elements=gpu_elements,
        actual_fraction=host_elements / expected_elements,
        observed_batched_16m=observed_batched_16m,
        max_h2d_numel=max_h2d_numel,
        update_mode=update_mode,
        observed_streamed_depth=observed_streamed_depth,
        max_streamed_batch_numel=max_streamed_batch_numel,
        h2d_fp32_elements=elements["h2d_fp32"],
        d2h_fp32_elements=elements["d2h_fp32"],
    )


def price_hybrid_optimizer(trace, placement, data, workers, expected_elements):
    """Price any calibrated hybrid optimizer placement and verify full shard coverage."""
    if not isinstance(placement, dict):
        raise ValueError("Missing optimizer placement metadata")
    if (placement.get("gradient_dtype") != "torch.float32"
            or placement.get("overlap") is not True
            or placement.get("pin_grad") is not True
            or placement.get("pin_param") is not True):
        raise ValueError("No matched concurrent optimizer calibration")
    fraction = placement.get("fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("Invalid optimizer offload fraction")
    pin_fp32_master = placement.get("pin_fp32_master", False)
    omp_threads = placement.get("omp_threads", 1)
    batched_16m = placement.get("batched_16m", False)
    if type(pin_fp32_master) is not bool or type(omp_threads) is not int or type(batched_16m) is not bool:
        raise ValueError("Invalid optimizer placement fields")

    summary = verify_hybrid_trace(trace, expected_elements)
    update_mode = placement.get("update_mode", "cpu_adam")
    if update_mode not in ("cpu_adam", "streamed_cuda_adam"):
        raise ValueError(f"Invalid optimizer update mode: {update_mode}")
    if update_mode != summary["update_mode"]:
        raise ValueError("Reported optimizer update mode disagrees with executed trace")
    if "actual_fraction" in placement:
        af = placement["actual_fraction"]
        if isinstance(af, bool) or not isinstance(af, (int, float)) or abs(float(af) - summary["actual_fraction"]) > 1e-6:
            raise ValueError("Reported optimizer offload fraction disagrees with executed trace")
    if summary["host_elements"] > 0 and batched_16m != summary["observed_batched_16m"]:
        raise ValueError("Reported optimizer batching disagrees with executed trace")

    if update_mode == "streamed_cuda_adam":
        pin_host_state = placement.get("pin_host_state", pin_fp32_master)
        if type(pin_host_state) is not bool or not (pin_fp32_master and pin_host_state):
            raise ValueError("Streamed CUDA Adam requires pinned host optimizer state")
        streamed_depth = placement.get("streamed_depth", summary["observed_streamed_depth"])
        if type(streamed_depth) is not int or streamed_depth != summary["observed_streamed_depth"] or streamed_depth < 1:
            raise ValueError("Reported streamed optimizer depth disagrees with executed trace")

    if placement.get("use_precision_aware_optimizer") is True and summary["host_elements"] == 0:
        adam_path = data / "train_adam_sm90.json"
        if not adam_path.is_file():
            raise ValueError("Missing H200 GPU precision-aware Adam calibration")
        store_rem = bool(placement.get("store_param_remainders", False))
        exp_avg_dt = str(placement.get("exp_avg_dtype", "torch.float32"))
        exp_avg_sq_dt = str(placement.get("exp_avg_sq_dtype", "torch.float32"))
        moment_dt = "torch.bfloat16" if (exp_avg_dt == "torch.bfloat16" and exp_avg_sq_dt == "torch.bfloat16") else "torch.float32"
        us = device_adam_us(
            json.loads(adam_path.read_text()),
            [expected_elements],
            placement["gradient_dtype"],
            moment_dt,
            store_rem,
        )
        return us, summary

    grid_path = data / "train_hybrid_opt_grid_sm90.json"
    if not grid_path.is_file():
        if (update_mode == "cpu_adam" and summary["host_elements"] == expected_elements
                and not pin_fp32_master and omp_threads == 1 and not batched_16m):
            # Legacy fallback only when the 8-GPU full-scale hybrid grid calibration is absent.
            return price_trace(trace, data, workers, expected_elements), summary
        raise ValueError("Missing 8-GPU hybrid optimizer grid calibration")
    # Always price via the 8-GPU concurrent H200 hybrid grid (with full-scale ~7.63B
    # NUMA/DRAM contention anchors) rather than the legacy 16 GiB working-set price_trace,
    # which underestimated full-offload 1-thread unpinned Adam by ~17-25s/step.
    grid_cost = HybridGridCost(json.loads(grid_path.read_text()), streaming_workers=workers)
    us = grid_cost.price_us(
        summary["actual_fraction"],
        pin_fp32_master=pin_fp32_master,
        omp_threads=omp_threads,
        batched_16m=batched_16m,
        elements=expected_elements,
        update_mode=update_mode,
        streamed_depth=summary["observed_streamed_depth"],
    )
    return us, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--elements", type=int, required=True,
                        help="Expected total derived from independent DDP shard geometry")
    args = parser.parse_args()
    record = json.loads(args.report.read_text())
    us, _ = price_hybrid_optimizer(record["optimizer_trace"], record["optimizer_placement"], args.data, args.workers, args.elements)
    print(json.dumps(dict(rank=record["rank"], optimizer_us=us)))
