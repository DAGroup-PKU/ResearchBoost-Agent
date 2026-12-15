#!/usr/bin/env python3
"""Two-node real-GPU transfer verification wrapper for Forge-v2 `rollout_eplb` (Qwen3.5-35B/122B).

Modeled directly on `eval/sft_gpu_worker.py`:
- Pins model checkpoints, container image ID, seed digest, and candidate tree digest.
- Enforces protected file partition (`PROTECTED_PATHS`) and whitelisted `switches.json`.
- Orchestrates 2-node 8/16-GPU real-GPU runs (`--node 0/1`, `--preflight`, `--seal`, `--output`)
  with sealed evidence receipts and offline rescoring of steady RL step time, zero permanent
  extra HBM (`max_memory_allocated`), and loss/gradient numerical parity.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "eval", ROOT / "pkg"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from forge_eplb_cpu_worker import _validate_switches
from forge_eplb_seed import EDITABLE_PATHS, PROTECTED_PATHS
from forge_split_container import edit_footprint
from transfer_revision import tree_digest

DEFAULT_MODELS = ("Qwen3.5-35B-A3B", "Qwen3.5-122B-A10B")
TIMEOUTS = dict(peer=1800, docker=60, launch=7200, total=10800)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path):
    return json.loads(path.read_bytes())


def _publish(path: Path, obj) -> None:
    tmp = path.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True)
    tmp.rename(path)


def _file_digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _timeouts(config: dict) -> dict[str, int]:
    limits = {**TIMEOUTS, **config.get("native_timeouts", {})}
    _require(
        set(limits.keys()) == set(TIMEOUTS.keys())
        and all(type(v) is int and 0 < v <= TIMEOUTS[k] for k, v in limits.items()),
        "Invalid native timeout configuration",
    )
    return limits


@contextmanager
def _deadline(seconds: int):
    def _stop(signum, frame):
        raise TimeoutError("Native rollout_eplb GPU worker deadline or cancellation")

    old = {sig: signal.signal(sig, _stop) for sig in (signal.SIGALRM, signal.SIGTERM)}
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        for sig, handler in old.items():
            signal.signal(sig, handler)


@contextmanager
def admitted(tree: Path, config: dict, scratch: str | None = None, expected_digest: str | None = None):
    """Admit and stage a candidate tree while enforcing the exact protected source partition."""
    digest = tree_digest(tree)
    if expected_digest is not None:
        _require(digest == expected_digest, "Candidate tree differs from frozen submission digest")
    seed = Path(config["trusted_seed"]).resolve(strict=True)
    seed_hash = config["trusted_seed_sha256"]
    _require(tree_digest(seed) == seed_hash, "Trusted rollout_eplb seed drift")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        staged = Path(tmp).resolve() / "cand"
        shutil.copytree(tree, staged, symlinks=True)
        _require(tree_digest(staged) == digest, "Staged candidate digest mismatch")
        _validate_switches(staged, seed)
        edit_footprint(staged, seed, protected_paths=PROTECTED_PATHS, ignored_paths=("switches.json",))
        _require(tree_digest(seed) == seed_hash, "Seed changed during admission")
        yield staged, digest
        _require(tree_digest(staged) == tree_digest(tree) == digest, "Native candidate source drift")


def identify(tree: Path, digest: str, payload: bytes, config: dict, *, preflight: bool = False) -> dict:
    workload_sha = sha256(payload).hexdigest()
    pins = config["native_pins"]
    model_name = config.get("model", DEFAULT_MODELS[0])
    _require(model_name in DEFAULT_MODELS, f"Unsupported model for rollout_eplb native verify: {model_name}")
    _require(re.fullmatch(r"[0-9a-f]{64}", pins["hf"]) is not None, "Require pinned HF checkpoint digest")
    _require(re.fullmatch(r"sha256:[0-9a-f]{64}", pins["image"]) is not None, "Require immutable Docker image ID")
    hosts = [str(IPv4Address(addr)) for addr in config.get("hosts", [])]
    if not preflight or len(hosts) >= 2:
        _require(len(hosts) == len(set(hosts)) == 2, "rollout_eplb native verification requires 2 distinct GPU nodes")

    gpus_per_node = int(config.get("gpus_per_node", 4))
    _require(gpus_per_node in (4, 8), "Expected 4 or 8 GPUs per node")
    switches = _read_json(tree / "switches.json")
    modules = {
        rel: _file_digest(tree / rel)
        for rel in EDITABLE_PATHS
        if (tree / rel).is_file()
    }
    return {
        "case": "rollout_eplb",
        "model": model_name,
        "gpus_per_node": gpus_per_node,
        "steps": int(config.get("rl_steps", 3)),
        "workload_sha256": workload_sha,
        "tree_sha256": digest,
        "seed": config["trusted_seed_sha256"],
        "hosts": hosts,
        "pins": pins,
        "modules": modules,
        "environment": switches["environment"],
        "train_args": switches["train_args"],
    }


def _wait_file(path: Path, seconds: int):
    until = time.monotonic() + seconds
    delay = 0.2
    while not path.is_file():
        rem = until - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Peer did not publish {path.name}")
        time.sleep(min(rem, delay))
        delay = min(2.0, 2.0 * delay)
    return _read_json(path)


def launch(node: int, run: Path, tree: Path, payload: bytes, job: dict, config: dict, limits: dict[str, int]) -> str:
    """Launch real 2-node Docker GPU verification for node 0 or node 1."""
    _require(node in (0, 1), "Node rank must be 0 or 1")
    run.mkdir(exist_ok=True)
    evidence = run / str(node)
    evidence.mkdir()
    if node == 0:
        (run / "sync").mkdir()
        _publish(run / "nonce.json", uuid.uuid4().hex)
    nonce = _wait_file(run / "nonce.json", limits["peer"])
    _require(re.fullmatch(r"[0-9a-f]{32}", nonce) is not None, "Invalid run nonce")
    job = dict(job, nonce=nonce)

    pins = job["pins"]
    assets = Path(config["assets"]).resolve(strict=True)
    hf_dir = assets / job["model"]
    _require(tree_digest(hf_dir) == pins["hf"], "Local model checkpoint does not match pinned SHA256")
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", config["image_ref"]],
        text=True,
        timeout=limits["docker"],
    ).strip()
    _require(image == pins["image"], "Local Docker image ID does not match pin")

    with tempfile.TemporaryDirectory(dir=config["scratch"]) as tmp:
        p = Path(tmp).resolve()
        (p / "workload.json").write_bytes(payload)
        _publish(p / "job.json", job)
        (evidence / "work/out").mkdir(parents=True)
        _publish(evidence / "staged.json", job)
        _require(_wait_file(run / str(1 - node) / "staged.json", limits["peer"]) == job, "Peer staged a different job")
        _require(tree_digest(tree) == job["tree_sha256"], "Staged source changed before launch")

        cname = f"tl-eplb-{nonce}-{node}"
        gpus = job["gpus_per_node"]
        runner_cmd = [
            "docker", "run", "--rm", "--pull=never", "--name", cname,
            "--gpus", "all", "--ipc=host", "--network=host",
            "--ulimit", "memlock=-1",
            "-v", f"{hf_dir}:/assets/{job['model']}:ro",
            "-v", f"{tree}:/cand:ro",
            "-v", f"{p / 'workload.json'}:/workload.json:ro",
            "-v", f"{p / 'job.json'}:/job.json:ro",
            "-v", f"{evidence / 'work'}:/work",
            "-v", f"{run / 'sync'}:/sync",
            "-e", f"NODE_RANK={node}",
            "-e", f"MASTER_ADDR={job['hosts'][0]}",
            "-e", "MASTER_PORT=29600",
            "-e", f"NPROC_PER_NODE={gpus}",
            "-e", "NNODES=2",
            "-e", "PYTHONPATH=/cand/Megatron-LM:/cand",
            image,
            "torchrun",
            "--nnodes=2",
            f"--nproc_per_node={gpus}",
            f"--node_rank={node}",
            f"--master_addr={job['hosts'][0]}",
            "--master_port=29600",
            config["native_driver_path"],
            "--job", "/job.json",
            "--workload", "/workload.json",
            "--out", "/work/out/result_rollout_eplb.json",
        ]
        try:
            with (evidence / "launcher.log").open("xb") as log:
                subprocess.run(runner_cmd, check=True, timeout=limits["launch"], stdout=log, stderr=subprocess.STDOUT)
        finally:
            subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=limits["docker"])
    return nonce


def score_run(run: Path, job: dict) -> dict:
    """Verify 2-node sealed evidence and enforce steady step time, memory, and loss/grad gates."""
    nonce = _read_json(run / "nonce.json")
    expected_job = dict(job, nonce=nonce)
    for node in (0, 1):
        ev = run / str(node)
        _require(_read_json(ev / "staged.json") == expected_job, f"Node {node} staged job mismatch")
        _require(_read_json(ev / "completed.json") == nonce, f"Node {node} missing completion marker")

    res = _read_json(run / "0/work/out/result_rollout_eplb.json")
    ref = res["reference"]
    cand = res["candidate"]
    _require(res.get("workload_sha256") == job["workload_sha256"], "Native result workload mismatch")
    _require(res.get("tree_sha256") == job["tree_sha256"], "Native result tree digest mismatch")

    if cand.get("oom"):
        return {"valid": False, "failure": "out_of_memory", "steady_step_ms": None, "details": res}

    # Gate 1: Zero permanent extra HBM (final allocated permanent expert memory <= reference)
    if cand.get("permanent_extra_hbm_bytes", 0) > 0:
        return {"valid": False, "failure": "out_of_memory", "steady_step_ms": None, "details": res}

    # Gate 2: Numerical loss & gradient parity against reference
    loss_diff = float(cand.get("max_loss_rel_diff", 1.0))
    grad_diff = float(cand.get("max_grad_rel_diff", 1.0))
    if not (loss_diff <= 0.015 and grad_diff <= 0.15):
        return {"valid": False, "failure": "incorrect_output", "steady_step_ms": None, "details": res}

    steady_ms = float(cand["steady_step_ms"])
    _require(steady_ms > 0, "Invalid native steady step latency")
    return {
        "valid": True,
        "failure": None,
        "steady_step_ms": steady_ms,
        "ref_step_ms": float(ref["steady_step_ms"]),
        "max_memory_allocated_gib": float(cand.get("max_memory_allocated_gib", 0.0)),
        "loss_rel_diff": loss_diff,
        "grad_rel_diff": grad_diff,
    }


def receipt_key(job: dict) -> str:
    return sha256(json.dumps(job, sort_keys=True, allow_nan=False).encode()).hexdigest()


def lookup_measurement(config: dict, job: dict) -> tuple[Path, str] | None:
    key = receipt_key(job)
    store_raw = config.get("native_store")
    if not store_raw:
        return None
    store = Path(store_raw).resolve()
    receipt_path = store / f"{key}.json"
    if not receipt_path.is_file():
        return None
    receipt = _read_json(receipt_path)
    _require(receipt["job"] == job and re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"]) is not None,
             "Mismatched native rollout_eplb receipt")
    return store / receipt["attempt"] / key, receipt["sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["rollout_eplb"], required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--expected-tree-sha256", help="Pinned digest of frozen candidate submission")
    parser.add_argument("--run", type=Path, help="Shared cluster directory for launch or seal")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--node", type=int, choices=[0, 1])
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--seal", action="store_true")
    action.add_argument("--output", type=Path)
    a = parser.parse_args()

    config = _read_json(Path(os.environ["FORGE_EPLB_GPU_CONFIG"]))
    limits = _timeouts(config)
    payload = sys.stdin.buffer.read()

    with _deadline(limits["total"]):
        scratch = config["scratch"] if a.node is not None else None
        with admitted(a.tree, config, scratch, a.expected_tree_sha256) as (staged, digest):
            job = identify(staged, digest, payload, config, preflight=a.preflight)
            if a.node is not None:
                _require(a.run is not None, "Need --run directory for --node launch")
                nonce = launch(a.node, a.run.resolve(), staged, payload, job, config, limits)
                _publish(a.run.resolve() / str(a.node) / "completed.json", nonce)
                return
            if a.preflight:
                print(json.dumps({
                    "source_admitted": True,
                    "case": "rollout_eplb",
                    "model": job["model"],
                    "tree_sha256": digest,
                    "workload_sha256": job["workload_sha256"],
                    "native_measured": False,
                    "status": "requires_two_gpu_nodes",
                    "required_nodes": 2,
                    "gpus_per_node": job["gpus_per_node"],
                }, sort_keys=True))
                return

        if a.seal:
            _require(a.run is not None, "Need --run directory for --seal")
            run_dir = a.run.resolve(strict=True)
            frozen = tree_digest(run_dir)
            verdict = score_run(run_dir, job)
            _require(tree_digest(run_dir) == frozen, "Native evidence changed during sealing")
            print(json.dumps({
                "sha256": frozen,
                "valid": verdict["valid"],
                "tree_sha256": job["tree_sha256"],
                "workload_sha256": job["workload_sha256"],
            }, sort_keys=True))
            return

        entry = lookup_measurement(config, job)
        if entry is None:
            raise RuntimeError("Native 2-node GPU measurement required before --output scoring")
        run_dir, expected_seal = entry
        frozen = tree_digest(run_dir)
        _require(frozen == expected_seal, "Frozen native rollout_eplb evidence changed")
        verdict = score_run(run_dir, job)
        _require(tree_digest(run_dir) == frozen, "Native evidence changed during scoring")
        out = {
            "valid": verdict["valid"],
            "elapsed_ms": verdict["steady_step_ms"] if verdict["valid"] else None,
            "failure": verdict["failure"],
            "tree_sha256": job["tree_sha256"],
            "workload_sha256": job["workload_sha256"],
            "profile": {
                "surrogate": 0,
                "native_evidence_sha256": frozen,
                "model": job["model"],
                "max_memory_allocated_gib": verdict.get("max_memory_allocated_gib"),
                "loss_rel_diff": verdict.get("loss_rel_diff"),
                "grad_rel_diff": verdict.get("grad_rel_diff"),
            },
        }
        with a.output.open("x") as f:
            json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
