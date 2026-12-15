#!/usr/bin/env python3
"""Trusted CPU scorer for original SFT candidate trees on a fixed 16-rank workload."""
import argparse
from hashlib import sha256
import json
import math
import os
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from sft_source import IllegalRevision, IncorrectWork, stage_candidate
from sft_split_replay import replay
from transfer_revision import tree_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pkg'))
from sft_inputs import CAPTURE_STEP, file_digest, registered, require

_GIB = float(1 << 30)


def build_sft_profile(report):
    """Extract deterministic timing, memory, and budget headroom metrics from score_sft_step report."""
    ranks = report["rank_memory_and_optimizer"]
    capacity = report["capacity"]
    opt_us = [r["optimizer_us"] for r in ranks]
    stage0 = [r for r in ranks if r["rank"] < 8]
    stage1 = [r for r in ranks if r["rank"] >= 8]
    headroom = capacity.get("headroom_bytes") or []

    def _over_budget(stage_rows):
        vals = []
        for r in stage_rows:
            if "over_budget_bytes" in r:
                vals.append(int(r["over_budget_bytes"]))
            elif r["rank"] < len(headroom):
                vals.append(max(0, -int(headroom[r["rank"]])))
            else:
                vals.append(0)
        return max(vals) if vals else 0

    def _stage_headroom_gib(stage_rows, top_key):
        if top_key in report and report[top_key] is not None:
            return round(float(report[top_key]), 3)
        vals = []
        for r in stage_rows:
            if "headroom_bytes" in r:
                vals.append(int(r["headroom_bytes"]))
            elif r["rank"] < len(headroom):
                vals.append(int(headroom[r["rank"]]))
            elif "budget_bytes" in r:
                vals.append(int(r["budget_bytes"]) - int(r["modeled_live_device_peak_bytes"]))
        return round(min(vals) / _GIB, 3) if vals else None

    metrics = {
        "covered_mesh_us": round(float(report["covered_mesh_us"]), 3),
        "max_optimizer_us": round(float(max(opt_us)), 3),
        "min_optimizer_us": round(float(min(opt_us)), 3),
        "stage0_peak_gib": round(max(r["modeled_live_device_peak_bytes"] for r in stage0) / _GIB, 3),
        "stage1_peak_gib": round(max(r["modeled_live_device_peak_bytes"] for r in stage1) / _GIB, 3),
        "stage0_headroom_gib": _stage_headroom_gib(stage0, "stage0_headroom_gib"),
        "stage1_headroom_gib": _stage_headroom_gib(stage1, "stage1_headroom_gib"),
        "over_budget_rank_count": len(capacity["over_budget_ranks"]),
        "stage0_over_budget_bytes": _over_budget(stage0),
        "stage1_over_budget_bytes": _over_budget(stage1),
    }
    if all("ddp_buffers_bytes" in r for r in ranks):
        metrics["ddp_buffer_gib"] = round(max(r["ddp_buffers_bytes"] for r in ranks) / _GIB, 3)
    if all("optimizer_gpu_live_bytes" in r for r in ranks):
        metrics["optimizer_gpu_live_gib"] = round(max(r["optimizer_gpu_live_bytes"] for r in ranks) / _GIB, 3)
    if all("schedule_peak_delta_bytes" in r for r in ranks):
        metrics["schedule_peak_delta_gib"] = round(max(r["schedule_peak_delta_bytes"] for r in ranks) / _GIB, 3)
        metrics["stage0_activation_peak_gib"] = round(max(r["schedule_peak_delta_bytes"] for r in stage0) / _GIB, 3)
        metrics["stage1_activation_peak_gib"] = round(max(r["schedule_peak_delta_bytes"] for r in stage1) / _GIB, 3)
    if all("budget_bytes" in r for r in ranks):
        metrics["stage0_usable_hbm_budget_gib"] = round(min(r["budget_bytes"] for r in stage0) / _GIB, 3)
        metrics["stage1_usable_hbm_budget_gib"] = round(min(r["budget_bytes"] for r in stage1) / _GIB, 3)
    return metrics


def input_profile(payload, workload, config, paths):
    # Old geometry-only payloads stay usable for CPU controls only. Never
    # silently downgrade a generated payload if its registry is incomplete.
    profile = dict(surrogate=1, numeric_surrogate=1, registered_inputs=0,
                   synthetic_routes=1, native_route_plan=0, native_equivalent=0,
                   calibration_scope='legacy_geometry_control')
    if 'inputs' not in workload:
        require(b'synthetic-qwen35-v1' not in payload, 'Missing input registry')
        return profile
    inputs = Path(workload['inputs'])
    plan = registered(payload, inputs, config['trusted_seed_sha256'])
    paths['rows'] = inputs / 'rows.bin'
    profile.update(registered_inputs=1, replay_step=CAPTURE_STEP, split=plan['split'],
                   row_store_sha256=plan['rows.bin'])
    if workload['routing'] == 'synthetic':
        profile['calibration_scope'] = 'registered_input_synthetic_route_control'
        return profile
    require(workload['routing'] == 'native_plan', 'Unknown routing source')
    directory = Path(workload['route_plan'])
    manifest = (directory / 'manifest.json').read_bytes()
    pin = sha256(manifest).hexdigest()
    require(pin == workload['route_manifest_sha256'], 'Wrong route manifest')
    data = json.loads(manifest)
    require(data['workload_sha256'] == sha256(payload).hexdigest() and
            data['routes_sha256'] == tree_digest(directory / 'routes'), 'Route capture drift')
    for path in (paths['expected_routes'], paths['profiles'] / 'native_deepep_routes.json'):
        require(json.loads(path.read_bytes())['route_manifest_sha256'] == pin,
                'Missing matching native plan calibration')
    paths['routes'] = directory / 'routes'
    profile.update(synthetic_routes=0, native_route_plan=1, route_manifest_sha256=pin,
                   calibration_scope='registered_input_recorded_plan_surrogate',
                   plan_source_tree=data['tree_sha256'], plan_evidence=data['evidence_sha256'])
    return profile


def numerical_match(actual, expected):
    for rank in range(16):
        name = f"numeric-{rank}.json"
        got, want = [json.loads((base / name).read_text()) for base in (actual, expected)]
        if type(got) is not dict or set(got) != {'losses', 'gradients'}:
            return False
        for field in ("losses", "gradients"):
            if type(got[field]) is not dict or got[field].keys() != want[field].keys():
                return False
            for key, ref in want[field].items():
                val = got[field][key]
                if field == "losses":
                    # These loss bounds and the relative gradient norm bound come
                    # from the original 122B judge. Test every rank and microbatch.
                    relative = .005 if key == "0" else .015
                    if not math.isfinite(val) or abs(val-ref) > min(.02, relative*max(abs(ref), 1e-6)):
                        return False
                else:
                    if len(ref) != len(val) or not all(math.isfinite(v) for v in val):
                        return False
                    if abs(val[0]-ref[0]) > .15*max(ref[0], 1e-8):
                        return False
                    # Compare the signed sample vector in the same norm, avoiding
                    # unstable per-coordinate relative errors near zero in BF16.
                    delta = math.dist(val[1:], ref[1:])
                    if delta > .15*max(math.hypot(*ref[1:]), ref[0], 1e-8):
                        return False
    return True


def score(tree, payload, config):
    identity = sha256(payload).hexdigest()
    workload = config["workloads"][identity]
    paths = {key: Path(value) for key, value in {**config["paths"], **workload["paths"]}.items()}
    expected = paths.pop("numerical_reference")
    input_identity = input_profile(payload, workload, config, paths)
    profile = input_identity.copy()  # execution evidence is not part of the input pin
    digest = tree_digest(tree)
    seed = Path(config["trusted_seed"]).resolve(strict=True)
    if tree_digest(seed) != config["trusted_seed_sha256"]:
        raise RuntimeError("Trusted SFT seed changed")
    with TemporaryDirectory() as folder:
        staged = Path(folder).resolve() / "submission"
        events = staged.parent / "frozen"
        try:
            stage_candidate(tree, seed, staged, digest, config["trusted_seed_sha256"])
            report = replay(SimpleNamespace(tree=staged, trusted_seed=seed, save_events=events,
                                            image=config["image"], response=1536,
                                            router_seed=workload["router_seed"], numerical=True, **paths))
            correct = numerical_match(events, expected)
            profile.update(execution_evidence=report['execution_evidence'], numeric_match=int(correct),
                           independent_work_match=1, **build_sft_profile(report))
        except (ValueError, SyntaxError, RecursionError, TypeError, IndexError, KeyError, OverflowError,
                subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and (exc.returncode in (125, 126, 127)
                                                                  or exc.cmd[1] != 'run'):
                raise  # unavailable image, daemon or entrypoint is not a workload outcome
            failure = ('invalid_candidate' if isinstance(exc, IllegalRevision) else
                       'incorrect_output' if isinstance(exc, IncorrectWork) else 'unsupported')
            print(f'SFT {failure}: {exc}', file=sys.stderr)
            return dict(valid=False, elapsed_ms=None, profile=profile, failure=failure,
                        tree_sha256=digest, workload_sha256=identity)
        if tree_digest(staged) != digest or tree_digest(seed) != config["trusted_seed_sha256"]:
            raise RuntimeError("Staged SFT sources changed during replay")
        failure = None
        if not correct:
            failure = "incorrect_output"
        elif report["capacity"]["over_budget_ranks"]:
            failure = "out_of_memory"
        elapsed = (report["covered_mesh_us"] + max(r["optimizer_us"] for r in report["rank_memory_and_optimizer"]))/1000
    if tree_digest(tree) != digest:
        raise RuntimeError("Candidate changed during pricing")
    if 'rows' in paths and file_digest(paths['rows']) != profile['row_store_sha256']:
        raise RuntimeError('Token store changed during pricing')
    if 'routes' in paths and input_profile(payload, workload, config, paths) != input_identity:
        raise RuntimeError('Route plan changed during pricing')
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid training step duration")
    return dict(valid=failure is None, elapsed_ms=None if failure else elapsed, profile=profile, failure=failure,
                tree_sha256=digest, workload_sha256=identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("sft",))
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(Path(os.environ["SFT_WORKER_CONFIG"]).read_text())
    result = score(args.tree, sys.stdin.buffer.read(), config)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
