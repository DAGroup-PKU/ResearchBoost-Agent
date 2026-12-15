#!/usr/bin/env python3
"""Trusted BS8 split-replay worker for the public RBA and frozen holdout protocol."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from bs8_framework import Unsupported, rejection
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from bs8_split_replay import replay
from transfer_revision import tree_digest


_BS8_MOE_COMPONENTS = frozenset({
    "routed_experts",
    "ep8_fused_experts",
    "ep4_fused_experts",
    "nvls_expert_and_poll",
    "router",
    "shared_gate_up",
    "shared_down",
})
_BS8_ATTN_COMPONENTS = frozenset({
    "paged_fa3",
    "gated_gqa4",
    "fp8_qkv_store",
    "attention_qkv",
    "attention_output",
})
_BS8_GDN_COMPONENTS = frozenset({
    "gdn_recurrence",
    "gdn_conv",
    "gdn_fused_conv",
    "gdn_unpack",
    "hopper_gdn",
    "gdn_ba",
    "gdn_output",
    "gdn_packed_input",
    "gdn_qkvz",
})
_BS8_COMM_COMPONENTS = frozenset({
    "all_reduce",
    "custom_ar_v2",
    "all_gather",
    "reduce_scatter",
    "sp_reduce_scatter_res",
    "sp_all_gather",
    "p2p_swap",
    "nvls_all_reduce_residual_norm",
    "nvls_projection_and_poll",
    "nvls_push_poll",
})
_BS8_SAMPLING_COMPONENTS = frozenset({
    "sampling",
    "dense_sampling",
    "sharded_local",
    "sharded_merge",
    "lm_head_mm",
    "hopper_lm_head",
    "logits_copy",
    "aten._to_copy.default",
    "aten.clone.default",
    "aten.copy_.default",
})
_BS8_TIMING_BUCKETS = ("moe_ms", "attn_ms", "gdn_ms", "comm_ms", "sampling_ms", "other_ms")


def _classify_bs8_component(name):
    if name in _BS8_MOE_COMPONENTS:
        return "moe_ms"
    if name in _BS8_ATTN_COMPONENTS:
        return "attn_ms"
    if name in _BS8_GDN_COMPONENTS:
        return "gdn_ms"
    if name in _BS8_COMM_COMPONENTS or (name.startswith("nvls_") and name != "nvls_embed_norm"):
        return "comm_ms"
    if name in _BS8_SAMPLING_COMPONENTS or name.startswith("distributed_sharded_sample"):
        return "sampling_ms"
    return "other_ms"


def build_bs8_profile(result, elapsed):
    """Aggregate public memory, component timing, and expert load skew metrics from a valid BS8 replay."""
    profile = {}
    memory = result.get("memory")
    if isinstance(memory, dict):
        profile.update(memory)
    else:
        profile.update(oom_stage=None, oom_rank=None, oom_requested_gib=None, oom_free_gib=None)

    steps = result.get("steps") or []
    if steps and len(steps) == len(elapsed):
        paired = sorted(zip(elapsed, steps), key=lambda item: item[0])
        mid = len(paired) // 2
        selected = [paired[mid]] if len(paired) % 2 == 1 else [paired[mid - 1], paired[mid]]
        totals = {bucket: 0.0 for bucket in _BS8_TIMING_BUCKETS}
        for _, step in selected:
            crit = step.get("device_timeline", {}).get("critical_path_us") or {}
            for name, us in crit.items():
                totals[_classify_bs8_component(name)] += float(us) / 1000.0
        for bucket in _BS8_TIMING_BUCKETS:
            profile[bucket] = round(totals[bucket] / len(selected), 3)

        skews = []
        for step in steps:
            ranks = step.get("ranks") or []
            if not ranks or not ranks[0].get("assignments"):
                continue
            num_layers = len(ranks[0]["assignments"])
            for layer in range(num_layers):
                counts = [r["assignments"][layer] for r in ranks]
                mean_c = sum(counts) / len(counts)
                skews.append(max(counts) / mean_c if mean_c > 0 else 1.0)
        if skews:
            profile["expert_load_skew"] = round(sum(skews) / len(skews), 4)
    return profile


def score(tree, payload, config):
    identity = sha256(payload).hexdigest()
    pinned = config["workloads"][identity]
    args = {k: Path(v) for k, v in config["paths"].items()}
    from bs8_workloads import seed_path, local_image, verified_package
    image = config['image']
    if 'package' in pinned:
        image = local_image(image)
        package = verified_package(config, payload, seed_path(config))
        args['package'] = package
        inputs, hashes = package/'inputs', package/'inputs/hashes.json'
    else:
        # Legacy four-digest controls are CPU-only; not a transfer workload.
        if 'native' in config:
            raise RuntimeError('Transfer requires a producer-attested BS8 package')
        inputs, hashes = Path(pinned['inputs']), Path(pinned['hashes'])
    args.update(tree=tree, inputs=inputs, hashes=hashes, seed=seed_path(config),
                expert_grid=list(map(Path, config['expert_grid'])), image=image,
                sampled_logprobs=True, sampler_multicast=True, residency=None)
    before = tree_digest(tree)
    if config.get('seed_sha256') and tree_digest(args['seed']) != config['seed_sha256']:
        raise RuntimeError('Trusted BS8 seed mismatch')
    try:
        with TemporaryDirectory() as folder:
            report = Path(folder) / 'dispatch.json'
            result = replay(SimpleNamespace(**args, dispatch_report=report))
            dispatch = json.loads(report.read_text())
    except (Unsupported, MemoryError) as exc:
        failure = 'out_of_memory' if isinstance(exc, MemoryError) else rejection(exc)
        err_profile = dict(getattr(exc, 'profile', {}) or {}) if isinstance(exc, MemoryError) else {}
        return dict(valid=False, failure=failure, elapsed_ms=None, profile=err_profile,
                    tree_sha256=before, workload_sha256=identity)
    hashes = json.loads(args["hashes"].read_text())
    if dispatch != dict(workload_sha256=hashes, checked_steps=4, layers_per_step=60, tokens_per_layer=8, topk=10):
        raise ValueError("Incomplete independent token/expert dispatch verification")
    elapsed = []
    for step, expected in zip(result["steps"], hashes, strict=True):
        if step["workload_sha256"] != expected or len(step["ranks"]) != 8:
            raise ValueError("Incomplete workload or rank coverage")
        for rank in step["ranks"]:
            if rank['unpriced_calls']:
                return dict(valid=False, failure='unsupported', elapsed_ms=None, profile={},
                            tree_sha256=before, workload_sha256=identity)
            if rank['events'].get('sampling') != 1:
                raise ValueError('Missing sampled decode work')
        duration = step["device_timeline"]["covered_us"] / 1000
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid replay duration")
        elapsed.append(duration)
    if tree_digest(tree) != before:
        raise RuntimeError("Submission changed during CPU scoring")
    profile = build_bs8_profile(result, elapsed)
    return dict(valid=True, elapsed_ms=median(elapsed), profile=profile, tree_sha256=before, workload_sha256=identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("bs8",), required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(os.environ["BS8_WORKER_CONFIG"]).read_text())
    result = score(args.tree, sys.stdin.buffer.read(), config)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
