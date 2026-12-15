#!/usr/bin/env python3
"""Trusted split-replay CPU worker for Forge-v2 `rollout_eplb`.

Conforms to the exact `run_transfer_blind.py` CLI contract:
  --case rollout_eplb --tree <dir> --output <json>
Reads serialized workload JSON bytes from stdin and writes:
  {valid, elapsed_ms, failure, profile, tree_sha256, workload_sha256}

Candidate execution runs in an isolated sandbox (Docker split-container when `image` is
configured, or a scrubbed `python3 -I` subprocess) with ZERO access to pricing tables
(pkg/cost.json, pkg/io.json, gpu_unit/data/*). All memory accounting, provenance & RAW/WAR
hazard checks, real-numeric witness verification, and multi-stream shared-link pricing run
independently on the trusted side.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "eval", ROOT / "pkg"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from forge_cluster_pricer import (
    CoverageGapError,
    ForgeCalibrationTables,
    ForgeClusterPricer,
    MemoryLimitError,
    RankMemoryReplay,
    load_calibration_tables,
)
from forge_eplb_seed import PROTECTED_PATHS, SWITCHES_JSON, materialize_seed
from forge_provenance import MoEExpertProvenance, PolicyViolationError, ProvenanceError
from forge_split_container import (
    IllegalRevision,
    IncorrectWork,
    StepBudgetExceeded,
    UnsupportedRevision,
    build_locked_docker_cmd,
    check_execution,
    edit_footprint,
    inspect_pinned_image,
    run_isolated_subprocess,
    snapshot_file,
)
from transfer_revision import tree_digest

MIB = 2**20
GIB = 2**30

FORBIDDEN_ENV_KEYS = frozenset({
    "PATH", "HOME", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "PYTHONPATH",
    "PYTHONHOME", "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "TMPDIR", "TMP", "TEMP",
    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "FORGE_EPLB_WORKER_CONFIG", "SFT_WORKER_CONFIG",
})


def make_workload(
    *,
    seed: int = 101,
    name: str = "hot_skew_xnode",
    skew: float = 7.0,
    cross_bias: float = 0.45,
    drift: float = 0.4,
    num_ranks: int = 8,
    node_size: int = 4,
    num_layers: int = 12,
    num_experts: int = 64,
    n_steps: int = 3,
    k_chunks: int = 3,
    spare_gib: float = 6.0,
) -> dict[str, Any]:
    """Generate a deterministic realistic 2-node co-located RL rollout + training workload."""
    rng = np.random.default_rng(int(seed))
    steps = []
    hot_centers = rng.integers(0, num_experts, size=(num_layers, 3))
    for st in range(n_steps):
        if st > 0 and drift > 0:
            mask = rng.random((num_layers, 3)) < drift
            hot_centers = np.where(mask, rng.integers(0, num_experts, size=(num_layers, 3)), hot_centers)
        chunks = []
        for ch in range(k_chunks):
            counts = np.zeros((num_ranks, num_layers, num_experts), dtype=np.int32)
            for l_idx in range(num_layers):
                base_p = np.ones(num_experts, dtype=np.float64)
                for h_e in hot_centers[l_idx]:
                    base_p[int(h_e)] += skew * (1.0 + 0.30 * ch)
                base_p /= base_p.sum()
                for r in range(num_ranks):
                    p = base_p.copy()
                    if cross_bias > 0 and num_ranks > node_size:
                        other_node = 1 - (r // node_size)
                        s_e = other_node * (num_experts // 2)
                        p[s_e : s_e + num_experts // 2] *= (1.0 + cross_bias)
                        p /= p.sum()
                    tok_per_rank = int(rng.integers(640, 960))
                    counts[r, l_idx] = rng.multinomial(tok_per_rank, p)
            chunks.append(counts)
        train_counts = sum(chunks) * 8
        steps.append({
            "chunks": [c.tolist() for c in chunks],
            "train": train_counts.tolist(),
        })
    return {
        "name": name,
        "seed": int(seed),
        "spare_gib": float(spare_gib),
        "config": {
            "num_ranks": int(num_ranks),
            "node_size": int(node_size),
            "num_layers": int(num_layers),
            "num_experts": int(num_experts),
            "expert_bytes": 128 * MIB,
            "shuffle_state_mult": 3,
            "act_bytes_per_layer": 192 * MIB,
            "base_hbm": 120 * GIB,
            "wire_bytes": 2 * 3072,
            "rollout_decode_steps": 4,
        },
        "steps": steps,
    }


def _validate_switches(tree: Path, seed: Path) -> dict[str, Any]:
    path = tree / "switches.json"
    ref_path = seed / "switches.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
        raise IllegalRevision("Invalid or missing switches.json")
    settings = json.loads(path.read_bytes())
    initial = json.loads(ref_path.read_bytes())
    if not isinstance(settings, dict) or set(settings.keys()) != set(initial.keys()):
        raise IllegalRevision("Unexpected keys in switches.json")
    env = settings.get("environment")
    args = settings.get("train_args")
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise IllegalRevision("Invalid environment in switches.json")
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        raise IllegalRevision("Invalid train_args in switches.json")
    for k in env:
        if k in FORBIDDEN_ENV_KEYS or k.startswith(("TRANSFER_LAW_", "SLIME_WITNESS_", "FORGE_")):
            raise IllegalRevision(f"Forbidden environment override in switches.json: {k}")
    allowed_flags = {"--ep-size", "--eplb-mode", "--eplb-double-buffer"}
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("--"):
            flag = tok.partition("=")[0]
            if flag not in allowed_flags:
                raise UnsupportedRevision(f"Unmodeled train_args flag in switches.json: {flag}")
        i += 1
    return settings


# Collector harness executed inside the isolated candidate container / subprocess.
# NEVER imports forge_cluster_pricer, cost.json, io.json, or gpu_unit/data.
_COLLECTOR_SCRIPT = r'''
import json
import os
from pathlib import Path
import sys

def main():
    seed_root = Path(sys.argv[1]).resolve()
    workload_path = Path(sys.argv[2]).resolve()
    edits_path = Path(sys.argv[3]).resolve()
    out_dir = Path(sys.argv[4]).resolve()
    step_budget = int(sys.argv[5])
    mount_prefix = sys.argv[6]

    sys.path.insert(0, str(seed_root / "Megatron-LM"))
    sys.path.insert(0, str(seed_root))
    helper_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(helper_dir))

    from forge_split_container import LineCoverageObserver, StepBudgetExceeded

    workload = json.loads(workload_path.read_bytes())
    edits = json.loads(edits_path.read_bytes())
    num_ranks = int(workload["config"]["num_ranks"])

    observer = LineCoverageObserver(
        seed_root,
        list(edits.keys()),
        mount_prefix=mount_prefix,
        step_budget=step_budget,
    )
    try:
        with observer:
            from slime.backends.megatron_utils.eplb_runtime import run_trace_and_numeric
            run_trace_and_numeric(workload, out_dir, observer=observer)
    except StepBudgetExceeded as exc:
        (out_dir / "step_budget_exceeded.txt").write_text(str(exc), encoding="utf-8")
        sys.exit(42)

    cov = observer.report()
    for r in range(num_ranks):
        (out_dir / f"coverage-{r}.json").write_text(json.dumps(cov, allow_nan=False))

if __name__ == "__main__":
    main()
'''


def _run_trusted_numeric_reference(seed: Path, workload: dict[str, Any], out_dir: Path) -> None:
    """Independently run the frozen baseline seed's small-model numerical reference."""
    # Execute in a clean isolated subprocess against the trusted seed so module caches never mix
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp).resolve()
        helper = tmp_path / "ref_runner.py"
        helper.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "seed = Path(sys.argv[1]).resolve()\n"
            "sys.path.insert(0, str(seed / 'Megatron-LM'))\n"
            "sys.path.insert(0, str(seed))\n"
            "from slime.backends.megatron_utils.eplb_runtime import _run_numeric_witness\n"
            "wl = json.loads(Path(sys.argv[2]).read_bytes())\n"
            "_run_numeric_witness(wl, Path(sys.argv[3]).resolve())\n",
            encoding="utf-8",
        )
        wl_file = tmp_path / "workload.json"
        wl_file.write_text(json.dumps(workload, allow_nan=False), encoding="utf-8")
        proc = run_isolated_subprocess(
            [str(helper), str(seed), str(wl_file), str(out_dir)],
            cwd=tmp_path,
            timeout_s=60,
            cpu_limit_s=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Trusted baseline numeric reference failed: {proc.stderr}")


def numerical_match(actual_dir: Path, expected_dir: Path, num_ranks: int) -> tuple[bool, str]:
    """Compare candidate small-model forward loss, gradients, and post-AdamW parameters/optimizer states."""
    for r in range(num_ranks):
        name = f"numeric-{r}.json"
        got = json.loads((actual_dir / name).read_bytes())
        want = json.loads((expected_dir / name).read_bytes())
        if type(got) is not dict or set(got.keys()) != {"losses", "gradients", "params"}:
            return False, f"Malformed numeric witness schema on rank {r}"
        for field in ("losses", "gradients", "params"):
            if type(got[field]) is not dict or got[field].keys() != want[field].keys():
                return False, f"Missing/extra keys in numeric witness '{field}' on rank {r}"
            for key, ref in want[field].items():
                val = got[field][key]
                if field == "losses":
                    if not isinstance(val, (int, float)) or not math.isfinite(val):
                        return False, f"Non-finite loss at rank {r} key {key}"
                    if abs(val - ref) > max(1e-6, 1e-3 * max(abs(ref), 1e-6)):
                        return False, f"Loss mismatch rank {r} key {key}: got {val:.6g}, want {ref:.6g}"
                else:
                    if not isinstance(val, list) or len(val) != len(ref) or not all(
                        isinstance(v, (int, float)) and math.isfinite(v) for v in val
                    ):
                        return False, f"Non-finite or bad-shape {field} at key {key}"
                    # Compare norm and sample vector
                    if abs(val[0] - ref[0]) > max(1e-6, 1e-3 * max(abs(ref[0]), 1e-8)):
                        return False, f"{field} norm mismatch at {key}: got {val[0]:.6g}, want {ref[0]:.6g}"
                    delta = math.dist(val[1:], ref[1:])
                    scale = max(math.hypot(*ref[1:]), abs(ref[0]), 1e-8)
                    if delta > max(1e-6, 1e-3 * scale):
                        return False, f"{field} vector mismatch at {key}: delta={delta:.6g}, scale={scale:.6g}"
    return True, "ok"


def verify_provenance_policy_only(
    provenance_log: list[dict[str, Any]],
    workload: dict[str, Any],
) -> None:
    """First-pass policy verification: owner shape/bounds & intra-node-only replicas (-> invalid_candidate)."""
    cfg = workload["config"]
    prov = MoEExpertProvenance(
        num_ranks=int(cfg["num_ranks"]),
        node_size=int(cfg["node_size"]),
        num_layers=int(cfg["num_layers"]),
        num_experts=int(cfg["num_experts"]),
        expert_bytes=int(cfg["expert_bytes"]),
        spare_bytes=int(round(float(workload["spare_gib"]) * GIB)),
    )
    for rec in provenance_log:
        op = rec.get("op")
        if op == "set_owner":
            prov.verify_owner_table(rec["owner"])
        elif op == "train_plan":
            prov.verify_owner_table(rec["owner"])
            step_id = int(rec["step_id"])
            reps_list = rec["replicas"]
            if len(reps_list) != prov.num_layers:
                raise PolicyViolationError(f"Expected {prov.num_layers} replica dicts, got {len(reps_list)}")
            for l_idx, lr in enumerate(reps_list):
                prov.verify_replica_plan(step_id, l_idx, rec["owner"][l_idx], {int(k): v for k, v in lr.items()})


def verify_provenance_full(
    provenance_log: list[dict[str, Any]],
    workload: dict[str, Any],
) -> None:
    """Full symbolic provenance verification: RAW/WAR sync, token conservation, temp slots, grad AR."""
    cfg = workload["config"]
    R = int(cfg["num_ranks"])
    NODE = int(cfg["node_size"])
    L = int(cfg["num_layers"])
    E = int(cfg["num_experts"])
    EXPERT_BYTES = int(cfg["expert_bytes"])
    spare_bytes = int(round(float(workload["spare_gib"]) * GIB))

    prov = MoEExpertProvenance(
        num_ranks=R,
        node_size=NODE,
        num_layers=L,
        num_experts=E,
        expert_bytes=EXPERT_BYTES,
        spare_bytes=spare_bytes,
    )
    step_owner: dict[int, list[list[int]]] = {}
    step_replicas: dict[int, list[dict[int, list[int]]]] = {}
    seen_steps: set[int] = set()
    completed_steps: set[int] = set()

    for rec in provenance_log:
        op = rec.get("op")
        if op == "set_owner":
            prov.verify_owner_table(rec["owner"])
        elif op == "train_plan":
            step_id = int(rec["step_id"])
            seen_steps.add(step_id)
            prov.verify_owner_table(rec["owner"])
            step_owner[step_id] = [list(row) for row in rec["owner"]]
            clean_all = []
            for l_idx, lr in enumerate(rec["replicas"]):
                clean_l = prov.verify_replica_plan(
                    step_id, l_idx, rec["owner"][l_idx], {int(k): v for k, v in lr.items()}
                )
                clean_all.append(clean_l)
            step_replicas[step_id] = clean_all
        elif op == "alloc_temp_slot":
            prov.alloc_temp_slot(int(rec["rank"]), str(rec["slot_id"]), int(rec["cap_experts"]))
        elif op == "free_temp_slot":
            prov.free_temp_slot(int(rec["rank"]), str(rec["slot_id"]))
        elif op == "write_temp_slot":
            prov.write_temp_slot(
                int(rec["rank"]), str(rec["stream"]), str(rec["slot_id"]), int(rec["layer_id"]), rec["experts"]
            )
        elif op == "read_temp_slot":
            prov.read_temp_slot(
                int(rec["rank"]), str(rec["stream"]), str(rec["slot_id"]), int(rec["layer_id"]), rec["experts"]
            )
        elif op == "record_event":
            prov.tracker.record_event(int(rec["rank"]), str(rec["stream"]), str(rec["event_id"]))
        elif op == "wait_event":
            prov.tracker.wait_event(int(rec["rank"]), str(rec["stream"]), str(rec["event_id"]))
        elif op == "dispatch":
            step_id = int(rec["step_id"])
            layer_id = int(rec["layer_id"])
            train_counts = workload["steps"][step_id]["train"]
            expected_r_e = [train_counts[r][layer_id] for r in range(R)]
            dispatched = [
                [{int(k): int(v) for k, v in d.items()} for d in row]
                for row in rec["dispatched"]
            ]
            prov.verify_token_conservation(
                step_id,
                layer_id,
                expected_r_e,
                dispatched,
                step_owner[step_id][layer_id],
                step_replicas[step_id][layer_id],
            )
        elif op == "replica_grad_ar":
            prov.record_replica_grad_ar(
                int(rec["step_id"]), int(rec["layer_id"]), int(rec["expert_id"]), rec["group"]
            )
        elif op == "step_complete":
            step_id = int(rec["step_id"])
            prov.verify_step_complete(step_id)
            completed_steps.add(step_id)
        else:
            raise CoverageGapError(f"Unrecognized provenance op: {op}")

    expected_steps = set(range(len(workload["steps"])))
    if completed_steps != expected_steps:
        raise ProvenanceError(f"Incomplete training steps: completed={sorted(completed_steps)}, expected={sorted(expected_steps)}")


def _resolve_workload(payload: bytes, config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    identity = sha256(payload).hexdigest()
    workloads_map = config.get("workloads", {})
    if identity in workloads_map:
        entry = workloads_map[identity]
        if isinstance(entry, dict) and "workload_file" in entry:
            return json.loads(Path(entry["workload_file"]).read_bytes()), identity
        if isinstance(entry, dict) and "steps" in entry:
            return entry, identity
    try:
        wl = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid rollout_eplb workload payload: {exc}") from exc
    if not isinstance(wl, dict) or "steps" not in wl or "config" not in wl:
        raise ValueError("Workload JSON missing required 'config' or 'steps' keys")
    return wl, identity


def score(tree: Path, payload: bytes, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Trusted CPU scorer for Forge-v2 `rollout_eplb` candidate trees."""
    config = dict(config or {})
    workload, workload_sha = _resolve_workload(payload, config)
    tree = Path(tree).resolve(strict=True)
    digest = tree_digest(tree)
    profile: dict[str, Any] = {
        "case": "rollout_eplb",
        "surrogate": 1,
        "workload_name": str(workload.get("name", "unnamed")),
    }

    with TemporaryDirectory() as folder:
        base = Path(folder).resolve()
        # Resolve or materialize trusted baseline seed
        if config.get("trusted_seed"):
            seed = Path(config["trusted_seed"]).resolve(strict=True)
            seed_digest = tree_digest(seed)
            if config.get("trusted_seed_sha256") and seed_digest != config["trusted_seed_sha256"]:
                raise RuntimeError("Trusted rollout_eplb seed changed")
        else:
            seed, seed_digest = materialize_seed(base / "trusted_seed")

        staged = base / "staged_submission"
        shutil.copytree(tree, staged, symlinks=True)
        if tree_digest(staged) != digest:
            raise RuntimeError("Staged submission digest mismatch")

        try:
            # 1. Admission: switches.json & protected partition + edit_footprint
            _validate_switches(staged, seed)
            edits = edit_footprint(
                staged,
                seed,
                protected_paths=PROTECTED_PATHS,
                ignored_paths=("switches.json",),
                mount_prefix="/seed/",
            )

            # 2. Isolated candidate execution (Docker split-container OR scrubbed python3 -I subprocess)
            collector_dir = base / "collector_helper"
            collector_dir.mkdir()
            shutil.copyfile(ROOT / "eval" / "forge_split_container.py", collector_dir / "forge_split_container.py")
            collector_script = collector_dir / "collect_eplb.py"
            collector_script.write_text(_COLLECTOR_SCRIPT, encoding="utf-8")

            wl_file = base / "workload.json"
            wl_file.write_text(json.dumps(workload, allow_nan=False), encoding="utf-8")
            wl_file.chmod(0o444)

            edits_file = base / "edits.json"
            edits_file.write_text(json.dumps(edits, allow_nan=False), encoding="utf-8")
            edits_file.chmod(0o444)

            drop = base / "drop"
            drop.mkdir()
            drop.chmod(0o777)

            frozen = base / "frozen"
            frozen.mkdir()

            step_budget = int(config.get("step_budget", 5_000_000))
            timeout_s = int(config.get("timeout_s", 60))

            if config.get("image"):
                pinned_img = inspect_pinned_image(str(config["image"]))
                cmd = build_locked_docker_cmd(
                    image=pinned_img,
                    command=[
                        "/helper/collect_eplb.py",
                        "/seed",
                        "/workload.json",
                        "/edits.json",
                        "/out",
                        str(step_budget),
                        "/seed/",
                    ],
                    mounts=[
                        (staged, "/seed", "ro"),
                        (collector_dir, "/helper", "ro"),
                        (wl_file, "/workload.json", "ro"),
                        (edits_file, "/edits.json", "ro"),
                        (drop, "/out", "rw"),
                    ],
                    collector=True,
                )
                proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, timeout=timeout_s)
            else:
                proc = run_isolated_subprocess(
                    [
                        str(collector_script),
                        str(staged),
                        str(wl_file),
                        str(edits_file),
                        str(drop),
                        str(step_budget),
                        "/seed/",
                    ],
                    cwd=base,
                    timeout_s=timeout_s,
                    cpu_limit_s=min(timeout_s, 45),
                )

            if proc.returncode == 42 or (drop / "step_budget_exceeded.txt").is_file():
                raise StepBudgetExceeded("Candidate exceeded deterministic step budget")
            if proc.returncode != 0:
                if proc.returncode in (125, 126, 127) and config.get("image"):
                    raise RuntimeError(f"Container infrastructure error ({proc.returncode}): {proc.stderr}")
                raise IncorrectWork(f"Candidate sandbox execution failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")

            # 3. Hardened trace extraction across trust boundary (O_NOFOLLOW | S_ISREG + byte cap)
            cfg = workload["config"]
            R = int(cfg["num_ranks"])
            NODE = int(cfg["node_size"])
            L = int(cfg["num_layers"])
            E = int(cfg["num_experts"])
            EXPERT_BYTES = int(cfg["expert_bytes"])
            ACT_BYTES = int(cfg.get("act_bytes_per_layer", 192 * MIB))
            BASE_HBM = int(cfg.get("base_hbm", 120 * GIB))
            spare_bytes = int(round(float(workload["spare_gib"]) * GIB))
            cap_bytes = BASE_HBM + L * (E // R) * EXPERT_BYTES + L * ACT_BYTES + spare_bytes

            per_rank_events: list[list[dict[str, Any]]] = []
            per_rank_memory: list[list[dict[str, Any]]] = []
            coverage_reports: list[dict[str, Any]] = []

            for r in range(R):
                for prefix in ("eplb_activity", "eplb_memory", "numeric", "coverage"):
                    fname = f"{prefix}-{r}.json"
                    snapshot_file(drop / fname, frozen / fname)
                per_rank_events.append(json.loads((frozen / f"eplb_activity-{r}.json").read_bytes()))
                per_rank_memory.append(json.loads((frozen / f"eplb_memory-{r}.json").read_bytes()))
                coverage_reports.append(json.loads((frozen / f"coverage-{r}.json").read_bytes()))

            snapshot_file(drop / "eplb_provenance.json", frozen / "eplb_provenance.json")
            provenance_log = json.loads((frozen / "eplb_provenance.json").read_bytes())

            # 4. Line-level edit execution evidence check (fail-closed -> unsupported)
            evidence = check_execution(edits, coverage_reports, require_observed=True, tree=staged, mount_prefix="/seed/")
            profile["execution_evidence"] = evidence

            # 5. Policy checks first (cross-node replicas, invalid owner array -> invalid_candidate)
            verify_provenance_policy_only(provenance_log, workload)

            # 6. Strict CachingAllocator HBM capacity check (-> out_of_memory)
            mem_check = RankMemoryReplay(R, cap_bytes)
            for r_mem in per_rank_memory:
                for mev in r_mem:
                    mem_check.apply(mev)

            # 7. Independent small-model real-numeric witness check (-> incorrect_output)
            ref_num_dir = base / "numeric_ref"
            ref_num_dir.mkdir()
            _run_trusted_numeric_reference(seed, workload, ref_num_dir)
            num_ok, num_reason = numerical_match(frozen, ref_num_dir, R)
            profile["numeric_match"] = int(num_ok)
            if not num_ok:
                raise IncorrectWork(f"Numeric witness failed: {num_reason}")

            # 8. Full symbolic provenance check (token conservation, RAW/WAR sync, zero perm extra HBM, grad AR)
            verify_provenance_full(provenance_log, workload)
            profile["provenance_ok"] = 1

            # Verify zero permanent extra HBM at cluster level (peak permanent expert bytes <= initial L*E)
            mem_summaries = mem_check.summaries()
            perm_start_tot = sum(m.permanent_bytes_start for m in mem_summaries)
            perm_peak_cluster = int(mem_check.cluster_perm_peak)
            if perm_peak_cluster > perm_start_tot:
                raise ProvenanceError(
                    f"Permanent expert HBM grew from {perm_start_tot} to {perm_peak_cluster} bytes "
                    f"(violates zero permanent extra HBM)"
                )
            if any(m.final_allocated != 0 for m in mem_summaries):
                raise ProvenanceError("Memory leak detected at end of step replay")
            profile["permanent_extra_hbm_bytes"] = int(max(0, perm_peak_cluster - perm_start_tot))
            profile["max_peak_allocated_gib"] = round(max(m.peak_allocated for m in mem_summaries) / float(GIB), 4)
            profile["max_peak_reserved_gib"] = round(max(m.peak_reserved for m in mem_summaries) / float(GIB), 4)

            # 9. Offline multi-stream shared-link pricing using SM90 tables + deterministic workload_sha256 jitter
            tables = load_calibration_tables()
            pricer = ForgeClusterPricer(
                num_ranks=R,
                node_size=NODE,
                capacity_bytes=cap_bytes,
                workload_sha256=workload_sha,
                jitter_amplitude=float(config.get("jitter_amplitude", 0.003)),
                tables=tables,
            )
            priced = pricer.price(per_rank_events, per_rank_memory)
            elapsed_ms = float(priced.total_ms)
            profile["sm_preemption_penalty_ms"] = round(priced.sm_preemption_penalty_ms, 4)
            profile["calibration_digest"] = priced.calibration_digest
            profile["event_count"] = priced.event_count
            profile["op_breakdown_ms"] = {k: round(v, 4) for k, v in priced.op_breakdown_ms.items()}

        except (IllegalRevision, PolicyViolationError) as exc:
            profile["error"] = str(exc)
            return {
                "valid": False,
                "elapsed_ms": None,
                "failure": "invalid_candidate",
                "profile": profile,
                "tree_sha256": digest,
                "workload_sha256": workload_sha,
            }
        except MemoryLimitError as exc:
            profile["error"] = str(exc)
            return {
                "valid": False,
                "elapsed_ms": None,
                "failure": "out_of_memory",
                "profile": profile,
                "tree_sha256": digest,
                "workload_sha256": workload_sha,
            }
        except (IncorrectWork, ProvenanceError) as exc:
            profile["error"] = str(exc)
            return {
                "valid": False,
                "elapsed_ms": None,
                "failure": "incorrect_output",
                "profile": profile,
                "tree_sha256": digest,
                "workload_sha256": workload_sha,
            }
        except (UnsupportedRevision, CoverageGapError) as exc:
            profile["error"] = str(exc)
            return {
                "valid": False,
                "elapsed_ms": None,
                "failure": "unsupported",
                "profile": profile,
                "tree_sha256": digest,
                "workload_sha256": workload_sha,
            }
        except (StepBudgetExceeded, subprocess.TimeoutExpired) as exc:
            profile["error"] = str(exc)
            return {
                "valid": False,
                "elapsed_ms": None,
                "failure": "latency_limit",
                "profile": profile,
                "tree_sha256": digest,
                "workload_sha256": workload_sha,
            }

        if tree_digest(staged) != digest or tree_digest(tree) != digest:
            raise RuntimeError("Candidate tree changed during scoring")

    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise ValueError(f"Invalid elapsed_ms: {elapsed_ms}")

    return {
        "valid": True,
        "elapsed_ms": elapsed_ms,
        "failure": None,
        "profile": profile,
        "tree_sha256": digest,
        "workload_sha256": workload_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("rollout_eplb",))
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg_path = os.environ.get("FORGE_EPLB_WORKER_CONFIG")
    config = json.loads(Path(cfg_path).read_text()) if cfg_path else {}
    payload = sys.stdin.buffer.read()
    result = score(args.tree, payload, config)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    main()
