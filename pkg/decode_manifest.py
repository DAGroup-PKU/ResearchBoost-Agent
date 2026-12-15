"""Run one archived 397B device-step configuration in a fresh trusted CPU worker."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path


def launch_config(manifest):
    if not isinstance(manifest, dict) or set(manifest) != {"environment", "server_args"}:
        raise ValueError("Expected a native switches manifest")
    env = manifest["environment"]
    flags = ("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", "SGLANG_OPT_SHARDED_SAMPLER")
    if not isinstance(env, dict) or any(k not in flags or v not in ("0", "1") for k, v in env.items()):
        raise ValueError("Unsupported device-step environment")
    argv = manifest["server_args"]
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError("Expected a list of native launch arguments")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--page-size", type=int, choices=(1, 64), required=True)
    parser.add_argument("--dp-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--enable-dp-attention", action="store_true")
    parser.add_argument("--enable-dp-lm-head", action="store_true")
    parser.add_argument("--chunked-prefill-size", type=int, default=8192)
    parser.add_argument("--scheduler-recv-interval", type=int)
    parser.add_argument("--disable-overlap-schedule", action="store_true")
    args = parser.parse_args(argv)
    if (args.dp_size > 1) != args.enable_dp_attention or (args.enable_dp_lm_head and not args.enable_dp_attention):
        raise ValueError("DP topology outside the calibrated 16-rank case")
    return args, env


class CapturedRouter:
    """Replay one full TP16 decode step and audit the native decisions it produced."""
    def __init__(self, record):
        import torch
        self.scores, self.ids, self.weights = (record[k] for k in ("scores", "selected", "weights"))
        lengths = record["sequence_lengths"]
        if (self.scores.shape != (60, 128, 512) or not self.scores.is_floating_point()
                or self.ids.shape != (60, 128, 10) or self.ids.dtype != torch.int64
                or self.weights.shape != self.ids.shape or not self.weights.is_floating_point()
                or not torch.isfinite(self.scores).all() or not torch.isfinite(self.weights).all()
                or self.ids.min() < 0 or self.ids.max() >= 512
                or lengths.shape != (128,) or lengths.dtype not in (torch.int32, torch.int64)
                or lengths.min() < 1):
            raise ValueError("Invalid BS128 native router record")
        self.lengths = lengths.tolist()
        self.histograms = [torch.bincount(layer.reshape(-1), minlength=512) for layer in self.ids]

    def check(self, layer, output):
        import torch
        expected, order = self.ids[layer].sort(-1)
        actual, replay_order = output.topk_ids.long().sort(-1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(output.topk_weights.gather(-1, replay_order).float(),
                                   self.weights[layer].gather(-1, order).float(), rtol=1e-4, atol=1e-5)


def diagnose(directory, manifest, workload, *, collective_profile=None, router_capture=None, scheduler_profile=None, arrival_profile=None, collective_launches=1):
    args, env = launch_config(manifest)
    for key in ("SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED", "SGLANG_OPT_SHARDED_SAMPLER"):
        os.environ[key] = env.get(key, "0")
    import torch
    from sglang_decode import decode_events

    torch.set_num_threads(1)
    captured = None
    if router_capture is not None:
        captured = CapturedRouter(torch.load(router_capture, map_location="cpu", weights_only=True))
        if "sequence_lengths" in workload and workload["sequence_lengths"] != captured.lengths:
            raise ValueError("Workload lengths differ from the captured decode step")
    lengths = captured.lengths if captured else workload["sequence_lengths"]
    if len(lengths) != 128:
        raise ValueError("Expected exactly 128 decode requests")
    network = None
    traces = []
    if collective_profile is not None:
        from decode_timeline import native_network_lookup
        if collective_profile["dp"] != args.dp_size:
            raise ValueError("Native collective profile topology differs from submitted configuration")
        network = native_network_lookup(collective_profile, launches=collective_launches)
    route_rows = Counter()
    def logits(layer, rows, width):
        if rows != len(lengths):
            raise RuntimeError("Expected the complete request batch at the gathered MoE router")
        route_rows[rows] += 1
        if captured:
            return captured.scores[layer]
        generator = torch.Generator(device="cpu").manual_seed(workload["router_seed"] + layer)
        return torch.randn(rows, width, device="cpu", generator=generator)

    from types import SimpleNamespace
    from sglang.srt.managers.scheduler_components.recv_skipper import SchedulerRecvSkipper
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    receive_steps = []
    def observe_scheduler():
        skipper = SchedulerRecvSkipper.maybe_create()
        mode = ForwardMode.DECODE
        batch = SimpleNamespace(forward_mode=mode, recv_skipper_forward_mode=
                                SchedulerRecvSkipper.derive_forward_mode([mode.value] * args.dp_size))
        receive_steps.append([i for i in range(1, 33) if skipper is None or skipper.handle(batch)])

    counts = Counter()
    routed_experts = sha256()
    for rank in range(16):
        visited = []
        def check_topk(layer, output):
            captured.check(layer, output)
            visited.append(layer)
        trace = decode_events(directory, 16, 128, logits, rank=rank, dp_size=args.dp_size,
                              dp_lm_head=args.enable_dp_lm_head, page_size=args.page_size,
                              typed_collectives=True, include_logits=True, capture_graph=True,
                              top_k=20, top_p=.95, page_decode_steps=32, sequence_lengths=lengths,
                              scheduler_recv_interval=args.scheduler_recv_interval, observe_scheduler=observe_scheduler,
                              chunked_prefill_size=args.chunked_prefill_size,
                              observe_topk=check_topk if captured else None)
        if captured and visited != list(range(60)):
            raise ValueError("Incomplete native router replay")
        if network is not None:
            traces.append(trace)
        local_rows = 128 // args.dp_size
        start = (rank // (16 // args.dp_size)) * local_rows
        attention = [event for op, _, event in trace if op == "attention_geometry"]
        if not attention or any(tuple(a[4]) != tuple(lengths[start:start+local_rows]) for a in attention):
            raise RuntimeError("Request lengths did not reach archived attention")
        for op, name, event in trace:
            if op == "expert_geometry":
                geometry, histogram, _ = event
                if captured and histogram != captured.histograms[name][rank * 32:(rank + 1) * 32].tolist():
                    raise ValueError("Rank-local expert workload differs from the native selections")
                routed_experts.update(json.dumps([rank, name, geometry, histogram]).encode())
                counts["interleaved_experts" if event[2] else "plain_experts"] += 1
            elif op == "sampling":
                counts[name] += 1
            elif op in ("all_gather", "all_reduce", "reduce_scatter"):
                counts[op] += 1
    if sum(route_rows.values()) != 16 * 60 or counts["interleaved_experts"] + counts["plain_experts"] != 16 * 60:
        raise RuntimeError("Incomplete 397B router or expert trace")
    if len(receive_steps) != 16 or any(s != receive_steps[0] for s in receive_steps):
        raise RuntimeError("Ranks disagree on receiving requests")
    interval = args.scheduler_recv_interval if args.scheduler_recv_interval is not None else 1
    host_path = Path(__file__).resolve().parents[1] / "gpu_unit/data/decode_scheduler_host_gloo.json"
    calibrated_host = json.loads(host_path.read_text())
    metadata = next(r["median_max_rank_us_per_step"] for r in calibrated_host["mlp_sync_info"] if r["dp"] == args.dp_size)
    host = next((r["median_max_rank_us_per_step"] for r in calibrated_host["entries"]
                 if (r["dp"], r["interval"]) == (args.dp_size, interval)), None)
    result = dict(ranks=16, router_source="native_capture" if captured else "seeded_random", standalone_host_receive_us_per_step=host,
                standalone_host_metadata_us_per_step=metadata, scheduler_receive_steps=receive_steps[0], device_events=dict(counts), request_lengths_verified=True,
                router_input_rows=dict(route_rows), rank_layer_expert_counts_sha256=routed_experts.hexdigest())

    if captured:
        # Hash the bytes actually loaded, independent of the path or serialization.
        digest = sha256()
        for tensor in (captured.scores, captured.ids, captured.weights):
            digest.update(str(tensor.dtype).encode())
            digest.update(tensor.contiguous().view(torch.uint8).numpy())
        digest.update(json.dumps(lengths).encode())
        result["router_step_sha256"] = digest.hexdigest()

    if network is not None:
        from decode_timeline import replay_profile
        result["collective_calibration_launches"] = collective_launches
        result["device_timeline"] = replay_profile(traces, network=network)
    if arrival_profile is not None and scheduler_profile is None:
        raise ValueError("Queue latency requires scheduler phase timings")
    if scheduler_profile is not None:
        if network is None:
            raise ValueError("Scheduler replay requires the calibrated device timeline")
        measured_interval = scheduler_profile["interval"]
        # The paired probe checked each call by delivering a rank-specific sentinel.
        if (scheduler_profile["dp"] != args.dp_size or type(measured_interval) is not int
                or measured_interval < 1
                or receive_steps[0] != list(range(measured_interval, 33, measured_interval))):
            raise ValueError("Host measurements do not match scheduler cadence or topology")
        from sglang_scheduler_replay import replay_scheduler
        result["scheduler_timeline"] = replay_scheduler(
            scheduler_profile, result["device_timeline"]["covered_us"],
            overlap=not args.disable_overlap_schedule, arrivals=arrival_profile)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--collective-profile", type=Path)
    parser.add_argument("--collective-launches", type=int, choices=(1, 16), default=1)
    parser.add_argument("--router-capture", type=Path)
    parser.add_argument("--scheduler-profile", type=Path)
    parser.add_argument("--arrival-profile", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.directory, json.loads(args.manifest.read_text()),
                              json.loads(args.workload.read_text()),
                              collective_launches=args.collective_launches, router_capture=args.router_capture,
                              arrival_profile=json.loads(args.arrival_profile.read_text()) if args.arrival_profile else None,
                              scheduler_profile=json.loads(args.scheduler_profile.read_text())
                              if args.scheduler_profile else None,
                              collective_profile=json.loads(args.collective_profile.read_text())
                              if args.collective_profile else None)))
