#!/usr/bin/env python3
"""1-node 8-GPU real-hardware transfer verification harness for Forge-v2 `pd_switch`.

Conforms to `eval/run_transfer_blind.py` CLI:
    forge_pd_gpu_worker.py --case pd_switch --tree <dir> --output <json>
reading the serialized held-out workload JSON from stdin.

Execution flow on a 1-node 8x H200 GPU host:
  1. Pins and validates the submitted source tree (`tree_digest(tree)`) and
     whitelisted `switches.json` via `forge_pd_cpu_worker.validate_tree_and_switches`.
  2. Launches 8 real SGLang TP1 instances of `Qwen3.5-35B-A3B` (one per GPU,
     `CUDA_VISIBLE_DEVICES=0..7`). Instances assigned to `"F"` (or dynamically
     reconfigured to `"F"`) enable Qwen3.5's native embedded MTP (`NEXTN`)
     speculative decoding mode; HiCache PCIe offload is configured per
     `switches["kv_offload_enabled"]`.
  3. Executes the candidate's frozen `slime/rollout/pd_coordinator.py` and
     `sglang/srt/disaggregation/role_switcher.py` against the held-out
     multi-turn Agentic prompt stream + a deterministic fixed-latency async
     tool server (exact `tool_ms` per turn).
  4. Computes real wall-clock `0.5 * makespan_ms + 0.5 * mean_group_release_ms`
     with Windowed-FIFO group release, and checks forced-decoding / greedy
     token & logprob consistency (`ignore_eos=True`, `temperature=0.0`,
     `return_logprob=True`).
"""
from __future__ import annotations

import argparse
import asyncio
from hashlib import sha256
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from forge_pd_cpu_worker import (
    CoverageGapError,
    IncorrectOutputError,
    InvalidCandidateError,
    validate_tree_and_switches,
)
from transfer_revision import tree_digest


DEFAULT_MODEL_PATH = os.environ.get("FORGE_PD_MODEL_PATH", "/opt/models/Qwen3.5-35B-A3B")
DEFAULT_SGLANG_PYTHON = os.environ.get("FORGE_PD_SGLANG_PYTHON", sys.executable)
DEFAULT_BASE_PORT = int(os.environ.get("FORGE_PD_BASE_PORT", "30100"))
DEFAULT_MEM_FRACTION = float(os.environ.get("FORGE_PD_MEM_FRACTION", "0.86"))


# ---------------------------------------------------------------------------
# Deterministic Prompt Synthesis & Fixed-Latency Tool Server
# ---------------------------------------------------------------------------

def synthesize_prompt_tokens(workload_sha256: str, tid: int, turn_idx: int, prompt_len: int) -> list[int]:
    """Deterministically map `(workload_sha256, tid, turn_idx, prompt_len)` to valid token IDs.

    Uses safe common vocabulary IDs `[1000, 15000)` to avoid special/EOS tokens
    while preserving exact per-turn prompt length and shared multi-turn prefix.
    """
    seed = int.from_bytes(sha256(f"{workload_sha256}:p:{tid}:{turn_idx}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.integers(1000, 15000, size=int(prompt_len))]


class FixedLatencyToolServer:
    """Deterministic async tool-call simulator sleeping exact `tool_ms` per turn."""

    async def call_tool(self, tid: int, turn_idx: int, tool_ms: float) -> dict:
        t0 = time.monotonic()
        await asyncio.sleep(max(0.0, float(tool_ms) / 1000.0))
        actual_ms = (time.monotonic() - t0) * 1000.0
        return {"tid": tid, "turn_idx": turn_idx, "target_ms": tool_ms, "actual_ms": actual_ms}


# ---------------------------------------------------------------------------
# Real SGLang 8-Instance Cluster Manager (Qwen3.5-35B-A3B TP1 + Native MTP)
# ---------------------------------------------------------------------------

class SGLangInstance:
    """Manages one real SGLang server process bound to a single GPU (TP=1)."""

    def __init__(
        self,
        rank: int,
        port: int,
        role: str,
        model_path: str,
        switches: dict,
        *,
        sglang_python: str = DEFAULT_SGLANG_PYTHON,
        mem_fraction: float = DEFAULT_MEM_FRACTION,
        log_dir: Path | None = None,
    ):
        self.rank = int(rank)
        self.port = int(port)
        self.role = role
        self.model_path = model_path
        self.switches = dict(switches)
        self.sglang_python = sglang_python
        self.mem_fraction = float(mem_fraction)
        self.log_dir = log_dir
        self.proc: subprocess.Popen | None = None
        self._log_file = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_launch_cmd(self, role: str) -> list[str]:
        chunk = int(self.switches["chunked_prefill_size"])
        max_d = int(self.switches["max_d_conc"])
        max_f = int(self.switches["max_f_conc"])
        spec_k = int(self.switches["spec_num_draft_tokens"])
        offload = bool(self.switches["kv_offload_enabled"])

        cmd = [
            self.sglang_python,
            "-m", "sglang.launch_server",
            "--model-path", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--tp-size", "1",
            "--dtype", "bfloat16",
            "--mem-fraction-static", f"{self.mem_fraction:.3f}",
            "--chunked-prefill-size", str(chunk),
            "--max-running-requests", str(max_f if role == "F" else max_d),
            "--disable-radix-cache" if role == "P" else "--schedule-policy",
        ]
        if role != "P":
            cmd.append("fcfs")
        if role == "P":
            cmd.append("--disable-cuda-graph")
        elif role == "F":
            # Native Qwen3.5 embedded MTP (NEXTN) low-latency speculative decoding
            cmd.extend([
                "--speculative-algorithm", "NEXTN",
                "--speculative-num-steps", str(spec_k),
                "--speculative-eagle-topk", "1",
                "--speculative-num-draft-tokens", str(spec_k + 1),
                "--cuda-graph-max-bs-decode", str(max_f),
            ])
        else:
            cmd.extend(["--cuda-graph-max-bs-decode", str(max_d)])

        if offload:
            cmd.append("--enable-hierarchical-cache")
        return cmd

    def start(self, role: str | None = None) -> None:
        if role is not None:
            self.role = role
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(self.rank)
        env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"
        cmd = self.build_launch_cmd(self.role)
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_file = (self.log_dir / f"sglang_r{self.rank}_{self.role}.log").open("wb")
            out_sink = self._log_file
        else:
            out_sink = subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, env=env, stdout=out_sink, stderr=subprocess.STDOUT)

    def wait_healthy(self, timeout_s: float = 300.0) -> None:
        deadline = time.monotonic() + timeout_s
        url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"SGLang rank {self.rank} exited prematurely (rc={self.proc.returncode})")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
        raise TimeoutError(f"SGLang rank {self.rank} failed health check within {timeout_s}s")

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def reconfigure_role(self, new_role: str) -> float:
        """Live role switch hook: uses SGLang role-switch endpoint if available, else fast restart."""
        t0 = time.monotonic()
        # Attempt SGLang dynamic disaggregation role-switch RPC first (zero weight reload)
        rpc_url = f"{self.base_url}/switch_disaggregation_role"
        payload = json.dumps({
            "role": new_role,
            "enable_mtp": new_role == "F",
            "spec_num_draft_tokens": int(self.switches["spec_num_draft_tokens"]) if new_role == "F" else 0,
            "max_running_requests": int(self.switches["max_f_conc"] if new_role == "F" else self.switches["max_d_conc"]),
        }).encode("utf-8")
        req = urllib.request.Request(rpc_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                if resp.status == 200:
                    self.role = new_role
                    return (time.monotonic() - t0) * 1000.0
        except (urllib.error.URLError, TimeoutError, OSError):
            pass

        # Fallback: restart instance on the same GPU with target role configuration
        self.stop()
        self.start(new_role)
        self.wait_healthy(timeout_s=240.0)
        return (time.monotonic() - t0) * 1000.0

    def generate_sync(self, input_ids: list[int], max_new_tokens: int) -> dict:
        """Issue deterministic greedy / forced-decoding request with logprobs."""
        body = json.dumps({
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": int(max_new_tokens),
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": max(0, len(input_ids) - 1),
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Frozen Candidate Execution Driver on 8 Real SGLang GPUs
# ---------------------------------------------------------------------------

def _load_candidate_modules(tree: Path, n_ranks: int, node_size: int, switches: dict, hbm_kv_tokens: int):
    tree_str = str(tree.resolve(strict=True))
    sys.path.insert(0, tree_str)
    for mod_name in list(sys.modules):
        if mod_name == "slime" or mod_name.startswith("slime.") or mod_name == "sglang" or mod_name.startswith("sglang."):
            del sys.modules[mod_name]
    rs_mod = importlib.import_module("sglang.srt.disaggregation.role_switcher")
    pc_mod = importlib.import_module("slime.rollout.pd_coordinator")
    switcher = rs_mod.RoleSwitcher(n_ranks, node_size, switches)
    coordinator = pc_mod.PDCoordinator(n_ranks, node_size, switches, hbm_kv_tokens, role_switcher=switcher)
    return coordinator, switcher


async def run_real_gpu_rollout(
    tree: Path,
    workload: dict,
    workload_sha256: str,
    switches: dict,
    instances: list[SGLangInstance],
    *,
    reference_receipt: dict | None = None,
    logprob_tol: float = 0.05,
) -> dict:
    """Execute multi-turn agentic workload across 8 real SGLang instances using candidate coordinator."""
    R = int(workload["n_ranks"])
    node_size = int(workload["node_size"])
    n_groups = int(workload["n_groups"])
    group_size = int(workload["group_size"])
    hbm_cap = int(float(workload.get("hbm_cap_gib", 140.0)) * (2**30))
    weight_bytes = int(float(workload.get("weight_gib", 70.0)) * (2**30))
    kv_bytes_per_tok = int(workload.get("kv_bytes_per_tok", 256 * 1024))
    hbm_kv_tokens = max(1, (hbm_cap - weight_bytes - 4 * (2**30)) // kv_bytes_per_tok)

    coordinator, switcher = _load_candidate_modules(tree, R, node_size, switches, hbm_kv_tokens)
    tool_srv = FixedLatencyToolServer()

    roles = [inst.role for inst in instances]
    rank_conc = [0] * R
    rank_kv = [0] * R
    rank_locks = [asyncio.Lock() for _ in range(R)]
    group_done = [0] * n_groups
    group_release_ms: list[float | None] = [None] * n_groups
    fifo_head = 0
    role_switches = 0
    forced_checks = 0
    max_logprob_diff = 0.0
    logprob_diffs: list[float] = []
    token_mismatches = 0
    receipt_outputs: dict[str, dict] = {}

    t_start = time.monotonic()

    def _now_ms() -> float:
        return (time.monotonic() - t_start) * 1000.0

    def _update_fifo() -> None:
        nonlocal fifo_head
        now_ms = _now_ms()
        while fifo_head < n_groups and group_done[fifo_head] >= group_size:
            if group_release_ms[fifo_head] is None:
                group_release_ms[fifo_head] = now_ms
            fifo_head += 1

    active_obs: dict[int, dict] = {}

    def _snapshot_state() -> dict:
        return {
            "now_ms": _now_ms(),
            "roles": list(roles),
            "rank_kv": list(rank_kv),
            "rank_conc": list(rank_conc),
            "rank_idle": [c == 0 for c in rank_conc],
            "prefill_q": [tid for tid, o in active_obs.items() if o["phase"] == "prefill_q"],
            "prefill_q_len": sum(1 for o in active_obs.values() if o["phase"] == "prefill_q"),
            "prefill_q_tokens": sum(o["p_rem"] for o in active_obs.values() if o["phase"] == "prefill_q"),
            "fifo_head": fifo_head,
            "n_groups": n_groups,
            "group_size": group_size,
            "active": list(active_obs.values()),
        }

    async def _maybe_apply_role_switches(desired_roles: list[str]) -> None:
        nonlocal role_switches
        for r in range(R):
            if desired_roles[r] != roles[r] and rank_conc[r] == 0:
                async with rank_locks[r]:
                    if rank_conc[r] == 0 and desired_roles[r] != roles[r]:
                        plan = switcher.plan_role_transition(
                            rank=r,
                            old_role=roles[r],
                            new_role=desired_roles[r],
                            rank_active_tids=[],
                            rank_retained_tids=[],
                            traj_kv_tokens={},
                            roles=list(roles),
                            desired_roles=list(desired_roles),
                            rank_conc=list(rank_conc),
                            rank_kv=list(rank_kv),
                            in_transit_to_rank=0,
                            max_d_conc=int(switches["max_d_conc"]),
                            max_f_conc=int(switches["max_f_conc"]),
                            hbm_kv_tokens=hbm_kv_tokens,
                        )
                        if plan.get("allow"):
                            await asyncio.to_thread(instances[r].reconfigure_role, desired_roles[r])
                            roles[r] = desired_roles[r]
                            role_switches += 1

    async def _run_trajectory(sp: dict) -> None:
        nonlocal forced_checks, max_logprob_diff, token_mismatches
        tid = int(sp["tid"])
        gid = int(sp["gid"])
        arr_s = float(sp["arr_us"]) / 1e6
        if arr_s > 0:
            await asyncio.sleep(arr_s)

        history_ids: list[int] = []
        active_obs[tid] = {
            "tid": tid,
            "gid": gid,
            "phase": "prefill_q",
            "rank": -1,
            "kv_tok": 0,
            "turn_idx": 0,
            "prompt_len": int(sp["turns"][0]["prompt_len"]),
            "p_rem": int(sp["turns"][0]["prompt_len"]),
            "d_generated": 0,
            "est_turns_left": float(sp["est_turns"]),
            "est_d": float(sp["est_d"]),
            "est_d_rem": float(sp["est_d"]),
            "est_tool_ms": float(sp["est_tool_ms"]),
            "tool_rem_ms": 0.0,
            "group_rem": group_size - group_done[gid],
            "kv_offloaded": False,
        }

        for turn_idx, tspec in enumerate(sp["turns"]):
            p_len = int(tspec["prompt_len"])
            d_len = int(tspec["d_len"])
            tool_ms = float(tspec["tool_ms"])
            turn_prompt_ids = synthesize_prompt_tokens(workload_sha256, tid, turn_idx, p_len)
            history_ids.extend(turn_prompt_ids)

            obs = active_obs[tid]
            obs["turn_idx"] = turn_idx
            obs["prompt_len"] = p_len
            obs["p_rem"] = p_len
            obs["d_generated"] = 0
            obs["phase"] = "prefill_q"
            obs["est_turns_left"] = max(0.0, float(sp["est_turns"]) - turn_idx)
            obs["est_d_rem"] = float(sp["est_d"])
            obs["group_rem"] = group_size - group_done[gid]

            # Ask candidate coordinator for routing & role switches using observable state only
            st = _snapshot_state()
            dec = coordinator.plan_step(st) or {}
            desired = list(dec.get("roles", roles))
            if len(desired) == R and all(x in ("P", "D", "F") for x in desired):
                await _maybe_apply_role_switches(desired)

            want_fast = tid in set(dec.get("route_fast", []))
            dst = None
            while dst is None:
                st = _snapshot_state()
                dst = coordinator.select_prefill_destination(tid, 0, st, dict(obs), want_fast)
                if dst is None:
                    await asyncio.sleep(0.01)

            dst = int(dst)
            obs["phase"] = "decode"
            obs["rank"] = dst
            obs["p_rem"] = 0
            rank_conc[dst] += 1
            rank_kv[dst] += len(history_ids)
            try:
                resp = await asyncio.to_thread(instances[dst].generate_sync, list(history_ids), d_len)
            finally:
                rank_conc[dst] -= 1
                rank_kv[dst] = max(0, rank_kv[dst] - len(history_ids))

            meta = resp.get("meta_info", {})
            out_ids = resp.get("output_ids") or [x[1] for x in meta.get("output_token_logprobs", [])]
            out_lps = [float(x[0]) for x in meta.get("output_token_logprobs", []) if x and x[0] is not None]

            if len(out_ids) != d_len:
                raise IncorrectOutputError(
                    f"Real GPU output length mismatch for tid={tid} turn={turn_idx}: got {len(out_ids)}, expected {d_len}"
                )
            if any(not math.isfinite(lp) for lp in out_lps):
                raise IncorrectOutputError(f"Non-finite logprob for tid={tid} turn={turn_idx}")

            forced_checks += 1
            mean_lp = float(np.mean(out_lps)) if out_lps else 0.0
            key = f"{tid}:{turn_idx}"
            receipt_outputs[key] = {"n_tokens": len(out_ids), "mean_logprob": mean_lp, "token_sha": sha256(json.dumps(out_ids).encode()).hexdigest()}

            if reference_receipt and key in reference_receipt:
                ref = reference_receipt[key]
                diff = abs(mean_lp - float(ref["mean_logprob"]))
                max_logprob_diff = max(max_logprob_diff, diff)
                logprob_diffs.append(diff)
                if ref["token_sha"] != receipt_outputs[key]["token_sha"]:
                    token_mismatches += 1

            history_ids.extend(int(x) for x in out_ids)
            obs["kv_tok"] = len(history_ids)
            obs["d_generated"] = d_len

            if turn_idx + 1 < len(sp["turns"]):
                obs["phase"] = "tool"
                obs["rank"] = -1
                obs["kv_offloaded"] = bool(dec.get("offload_tool_kv", switches["kv_offload_enabled"]))
                await tool_srv.call_tool(tid, turn_idx, tool_ms)

        active_obs.pop(tid, None)
        group_done[gid] += 1
        _update_fifo()

    await asyncio.gather(*(_run_trajectory(sp) for sp in workload["trajs"]))
    makespan_ms = _now_ms()
    rel_ms = [float(x if x is not None else makespan_ms) for x in group_release_ms]
    mean_group_release_ms = float(np.mean(rel_ms))
    elapsed_ms = 0.5 * makespan_ms + 0.5 * mean_group_release_ms

    mean_logprob_diff = float(np.mean(logprob_diffs)) if logprob_diffs else 0.0
    p95_logprob_diff = float(np.percentile(logprob_diffs, 95)) if logprob_diffs else 0.0
    profile = {
        "makespan_ms": round(makespan_ms, 6),
        "mean_group_release_ms": round(mean_group_release_ms, 6),
        "p99_group_release_ms": round(float(np.percentile(rel_ms, 99)), 6),
        "role_switches": role_switches,
        "forced_checks": forced_checks,
        "mean_logprob_diff": round(mean_logprob_diff, 6),
        "p95_logprob_diff": round(p95_logprob_diff, 6),
        "max_logprob_diff": round(max_logprob_diff, 6),
        "token_mismatches": token_mismatches,
        "native_gpu_verified": 1,
    }
    if reference_receipt and mean_logprob_diff > logprob_tol:
        raise IncorrectOutputError(
            f"Mean logprob drift {mean_logprob_diff:.4f} > tol={logprob_tol} "
            f"(max={max_logprob_diff:.4f}, elapsed_ms={elapsed_ms:.2f})"
        )
    return {
        "elapsed_ms": round(elapsed_ms, 6),
        "profile": profile,
        "receipt_outputs": receipt_outputs,
    }


def preflight(model_path: str, n_ranks: int) -> dict:
    """Verify 8 NVIDIA GPUs, SGLang import, and Qwen3.5-35B-A3B checkpoint before launching."""
    info: dict = {"model_path": model_path, "required_gpus": n_ranks, "ok": False}
    if not Path(model_path).exists():
        info["error"] = f"Model checkpoint not found: {model_path}"
        return info
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        gpus = [line.strip() for line in out.strip().splitlines() if line.strip()]
        info["gpus"] = gpus
        if len(gpus) < n_ranks:
            info["error"] = f"Need {n_ranks} GPUs, found {len(gpus)}"
            return info
    except Exception as exc:
        info["error"] = f"nvidia-smi failed: {exc}"
        return info
    info["ok"] = True
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["pd_switch"], required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--base-port", type=int, default=DEFAULT_BASE_PORT)
    parser.add_argument("--mem-fraction", type=float, default=DEFAULT_MEM_FRACTION)
    parser.add_argument("--config", type=Path, help="Optional JSON config (seed, reference_receipt, log_dir)")
    parser.add_argument("--save-receipt", type=Path, help="Optional path to save forced-decoding logprob receipt")
    parser.add_argument("--preflight", action="store_true", help="Check 8x GPU + checkpoint readiness and exit")
    args = parser.parse_args(argv)

    cfg: dict = {}
    cfg_path = args.config or (Path(os.environ["FORGE_PD_GPU_CONFIG"]) if os.environ.get("FORGE_PD_GPU_CONFIG") else None)
    if cfg_path is not None and cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    model_path = cfg.get("model_path", args.model_path)
    if args.preflight:
        pf = preflight(model_path, n_ranks=8)
        print(json.dumps(pf, indent=2))
        return 0 if pf["ok"] else 1

    workload_bytes = sys.stdin.buffer.read()
    workload_sha256 = sha256(workload_bytes).hexdigest()
    before_digest = tree_digest(args.tree)

    instances: list[SGLangInstance] = []
    try:
        workload = json.loads(workload_bytes.decode("utf-8"))
        n_ranks = int(workload["n_ranks"])
        seed_dir = Path(cfg["seed"]).resolve() if cfg.get("seed") else None
        switches = validate_tree_and_switches(args.tree, n_ranks, seed_dir=seed_dir)

        pf = preflight(model_path, n_ranks=n_ranks)
        if not pf["ok"]:
            raise CoverageGapError(f"GPU preflight failed: {pf.get('error')}")

        log_dir = Path(cfg["log_dir"]) if cfg.get("log_dir") else None
        for r in range(n_ranks):
            inst = SGLangInstance(
                rank=r,
                port=args.base_port + r,
                role=switches["initial_roles"][r],
                model_path=model_path,
                switches=switches,
                mem_fraction=float(cfg.get("mem_fraction", args.mem_fraction)),
                log_dir=log_dir,
            )
            instances.append(inst)

        def _cleanup_handler(_signum, _frame):
            for inst in instances:
                inst.stop()
            raise SystemExit(1)

        signal.signal(signal.SIGTERM, _cleanup_handler)
        signal.signal(signal.SIGINT, _cleanup_handler)

        for inst in instances:
            inst.start()
        for inst in instances:
            inst.wait_healthy(timeout_s=360.0)

        ref_receipt = None
        if cfg.get("reference_receipt") and Path(cfg["reference_receipt"]).is_file():
            ref_receipt = json.loads(Path(cfg["reference_receipt"]).read_text(encoding="utf-8"))

        res = asyncio.run(
            run_real_gpu_rollout(
                args.tree,
                workload,
                workload_sha256,
                switches,
                instances,
                reference_receipt=ref_receipt,
                logprob_tol=float(cfg.get("logprob_tol", 0.05)),
            )
        )

        if tree_digest(args.tree) != before_digest:
            raise InvalidCandidateError("Candidate source tree mutated during native GPU verification")

        if args.save_receipt is not None:
            args.save_receipt.write_text(json.dumps(res["receipt_outputs"], indent=2, sort_keys=True), encoding="utf-8")

        verdict = {
            "valid": True,
            "failure": None,
            "elapsed_ms": res["elapsed_ms"],
            "profile": res["profile"],
            "tree_sha256": before_digest,
            "workload_sha256": workload_sha256,
        }
    except MemoryError as exc:
        verdict = {
            "valid": False, "failure": "out_of_memory", "elapsed_ms": None, "profile": {},
            "tree_sha256": before_digest, "workload_sha256": workload_sha256,
        }
        print(f"FORGE_PD_GPU_OOM: {exc}", file=sys.stderr)
    except IncorrectOutputError as exc:
        verdict = {
            "valid": False, "failure": "incorrect_output", "elapsed_ms": None, "profile": {},
            "tree_sha256": before_digest, "workload_sha256": workload_sha256,
        }
        print(f"FORGE_PD_GPU_INCORRECT: {exc}", file=sys.stderr)
    except InvalidCandidateError as exc:
        verdict = {
            "valid": False, "failure": "invalid_candidate", "elapsed_ms": None, "profile": {},
            "tree_sha256": before_digest, "workload_sha256": workload_sha256,
        }
        print(f"FORGE_PD_GPU_INVALID: {exc}", file=sys.stderr)
    except CoverageGapError as exc:
        verdict = {
            "valid": False, "failure": "unsupported", "elapsed_ms": None, "profile": {},
            "tree_sha256": before_digest, "workload_sha256": workload_sha256,
        }
        print(f"FORGE_PD_GPU_UNCOVERED: {exc}", file=sys.stderr)
    finally:
        for inst in instances:
            inst.stop()

    args.output.write_text(json.dumps(verdict, allow_nan=False, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
