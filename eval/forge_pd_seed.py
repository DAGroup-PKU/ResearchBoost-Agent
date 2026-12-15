#!/usr/bin/env python3
"""Materialize the frozen Forge-v2 `pd_switch` SGLang/Slime seed tree and workloads.

The frozen seed tree provides a clean baseline for 8-instance disaggregated
P/D/F multi-turn agentic rollout serving of Qwen3.5-35B-A3B (TP1 per GPU,
with native Qwen3.5 MTP / NEXTN speculative decode in `F` mode):

  - slime/rollout/pd_coordinator.py
      Baseline static P/D split, naive round-robin prefill->decode routing,
      no dynamic role switching, no fast speculative drain, no tool-wait KV offload.
  - sglang/srt/disaggregation/role_switcher.py
      Baseline P<->D<->F role transition planner, NVLink/RoCE live KV migration,
      HiCache PCIe tool-wait KV offload/reload, and CUDA graph capture hooks.
  - switches.json
      Whitelisted scheduler configuration parameters.
  - forge_pd_task.txt
      Neutral task specification without algorithmic hints.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from transfer_revision import tree_digest


EDITABLE_FILES = (
    "slime/rollout/pd_coordinator.py",
    "sglang/srt/disaggregation/role_switcher.py",
    "switches.json",
)

WHITELISTED_SWITCH_KEYS = frozenset({
    "initial_roles",
    "chunked_prefill_size",
    "max_d_conc",
    "max_f_conc",
    "spec_num_draft_tokens",
    "kv_offload_enabled",
})

DEFAULT_SWITCHES = {
    "initial_roles": ["P", "D", "D", "D", "P", "D", "D", "D"],
    "chunked_prefill_size": 8192,
    "max_d_conc": 32,
    "max_f_conc": 4,
    "spec_num_draft_tokens": 3,
    "kv_offload_enabled": False,
}


FORGE_PD_TASK_TXT = """\
# Task: Multi-Turn Agentic Rollout Serving on 8 Disaggregated SGLang Instances

Optimize multi-turn agentic rollout serving of Qwen3.5-35B-A3B (TP1 per GPU)
across an 8-GPU cluster running SGLang instances coordinated by Slime.

## Editable Files
You may edit ONLY the following files in this source tree:
- `slime/rollout/pd_coordinator.py`
- `sglang/srt/disaggregation/role_switcher.py`
- `switches.json` (whitelisted keys only: `initial_roles`, `chunked_prefill_size`,
  `max_d_conc`, `max_f_conc`, `spec_num_draft_tokens`, `kv_offload_enabled`)

All CUDA/Triton kernels, model weights, MTP speculative acceptance checks,
external tool latency callbacks, and workload definitions are fixed.

## Hardware Environment
- 8 NVIDIA H200 GPUs (140 GiB HBM3e per GPU; model weights occupy ~70 GiB per GPU).
- Intra-node GPU-to-GPU KV transfer runs over NVLink; cross-node transfers (when
  topology spans multiple nodes) run over 200 Gb/s RoCE NICs.
- Each GPU connects to host pinned DRAM over PCIe for asynchronous KV cache
  offload (D2H) and reload (H2D).
- Concurrent transfers contend on shared NVLink, RoCE, and PCIe links, and
  concurrent KV migration contends for GPU SM resources with active decode.

## Instance Serving Modes
Each of the 8 SGLang instances operates in one of three roles:
- `"P"`: Chunked prefill engine (eager execution, up to `chunked_prefill_size`
  tokens per iteration). After completing a turn's prompt prefill, the KV cache
  is transferred to a decode instance.
- `"D"`: High-throughput batched decode engine (CUDA graph captured, up to
  `max_d_conc` concurrent trajectories).
- `"F"`: Low-latency speculative decode engine using Qwen3.5's native embedded
  MTP (`NEXTN`) layer (CUDA graph captured, up to `max_f_conc` concurrent
  trajectories, drafting `spec_num_draft_tokens` tokens per verification cycle).

Changing an instance's role incurs real hardware costs:
- Leaving `"D"` or `"F"` to become `"P"` requires draining or explicitly migrating
  all resident live KV caches to other decode instances first.
- Entering `"D"` or `"F"` requires CUDA graph capture and KV pool reorganization.
- Switching between `"D"` and `"F"` requires recapturing CUDA graphs for the new
  execution mode and respecting target concurrency limits.

## Workload & Correctness Semantics
- Trajectories arrive online in prompt groups. Each trajectory has one or more
  turns: prefill prompt tokens -> decode response tokens -> (except final turn)
  wait for an external tool response -> prefill the next turn on top of existing
  KV cache.
- While a trajectory waits for a tool call, its KV cache can either remain in
  GPU HBM or be offloaded to host pinned memory over PCIe and reloaded before
  the next turn's prefill.
- Prompt groups are released in strict FIFO order: group `g` is released once
  all trajectories in group `g` finish and all earlier groups `< g` have been
  released.
- At scheduling time, the coordinator only observes arrival-time state and noisy
  online forecasts (`est_turns_left`, `est_d`, `est_d_rem`, `est_tool_ms`,
  `tool_rem_ms`). True future decode lengths, tool latencies, and per-step MTP
  acceptance counts are unobserved.
- Every trajectory must complete all turns with exact contiguous prefill, valid
  KV residency at every decode step, no dropped live KV during role transitions,
  and per-GPU HBM usage within capacity.

## Objective
Minimize the combined rollout latency metric:
    0.5 * makespan_ms + 0.5 * mean_group_release_ms
"""


ROLE_SWITCHER_PY = '''\
"""SGLang disaggregated instance role switcher, KV migration, and HiCache offload hooks.

This module is executed both by the virtual 8-instance CPU replay harness and by
the real 8-GPU SGLang transfer verification harness.
"""
from __future__ import annotations


class RoleSwitcher:
    """Plans P<->D<->F role transitions, NVLink/RoCE KV transfers, and PCIe tool offload."""

    def __init__(self, n_ranks: int, node_size: int, switches: dict):
        self.n_ranks = int(n_ranks)
        self.node_size = max(1, int(node_size))
        self.switches = dict(switches)

    def cuda_graph_capture_spec(
        self,
        role: str,
        max_d_conc: int,
        max_f_conc: int,
        spec_num_draft_tokens: int,
    ) -> dict:
        """Return CUDA graph batch-size buckets and MTP settings for a target role."""
        if role == "P":
            return {
                "capture_graph": False,
                "graph_batch_sizes": [],
                "enable_mtp": False,
                "spec_num_draft_tokens": 0,
            }
        if role == "F":
            buckets = [b for b in (1, 2, 4, 8) if b <= max_f_conc]
            if max_f_conc not in buckets:
                buckets.append(int(max_f_conc))
            return {
                "capture_graph": True,
                "graph_batch_sizes": sorted(set(buckets)),
                "enable_mtp": True,
                "spec_num_draft_tokens": int(spec_num_draft_tokens),
            }
        # role == "D"
        buckets = [b for b in (1, 2, 4, 8, 16, 32) if b <= max_d_conc]
        if max_d_conc not in buckets:
            buckets.append(int(max_d_conc))
        return {
            "capture_graph": True,
            "graph_batch_sizes": sorted(set(buckets)),
            "enable_mtp": False,
            "spec_num_draft_tokens": 0,
        }

    def build_kv_transfer_plan(
        self,
        src_rank: int,
        dst_rank: int,
        tid: int,
        kv_tokens: int,
        node_size: int | None = None,
    ) -> dict:
        """Build a live KV transfer plan between disaggregated SGLang instances."""
        ns = self.node_size if node_size is None else max(1, int(node_size))
        same_node = (int(src_rank) // ns) == (int(dst_rank) // ns)
        return {
            "src_rank": int(src_rank),
            "dst_rank": int(dst_rank),
            "tid": int(tid),
            "kv_tokens": int(kv_tokens),
            "transport": "nvlink" if same_node else "roce",
            "async_stream": True,
        }

    def plan_tool_kv_offload(
        self,
        rank: int,
        tid: int,
        kv_tokens: int,
        offload_enabled: bool,
    ) -> dict:
        """Decide whether to offload KV cache to host pinned memory on tool wait."""
        if offload_enabled and kv_tokens > 0:
            return {
                "action": "offload_pcie_d2h",
                "rank": int(rank),
                "tid": int(tid),
                "kv_tokens": int(kv_tokens),
                "async_dma": True,
            }
        return {
            "action": "retain_hbm",
            "rank": int(rank),
            "tid": int(tid),
            "kv_tokens": int(kv_tokens),
            "async_dma": False,
        }

    def plan_tool_kv_reload(
        self,
        target_rank: int,
        tid: int,
        kv_tokens: int,
        was_offloaded: bool,
        holding_rank: int,
    ) -> dict:
        """Decide how to make a returning multi-turn trajectory's KV resident on target_rank."""
        if kv_tokens <= 0:
            return {"action": "none", "target_rank": int(target_rank), "tid": int(tid), "kv_tokens": 0}
        if was_offloaded:
            return {
                "action": "reload_pcie_h2d",
                "target_rank": int(target_rank),
                "tid": int(tid),
                "kv_tokens": int(kv_tokens),
                "async_dma": True,
            }
        if int(holding_rank) == int(target_rank):
            return {
                "action": "local_hit",
                "target_rank": int(target_rank),
                "tid": int(tid),
                "kv_tokens": int(kv_tokens),
            }
        return {
            "action": "migrate_peer",
            "src_rank": int(holding_rank),
            "target_rank": int(target_rank),
            "tid": int(tid),
            "kv_tokens": int(kv_tokens),
            "transport": "nvlink" if (int(holding_rank) // self.node_size) == (int(target_rank) // self.node_size) else "roce",
            "async_stream": True,
        }

    def plan_role_transition(
        self,
        rank: int,
        old_role: str,
        new_role: str,
        rank_active_tids: list[int],
        rank_retained_tids: list[int],
        traj_kv_tokens: dict[int, int],
        roles: list[str],
        desired_roles: list[str],
        rank_conc: list[int],
        rank_kv: list[int],
        in_transit_to_rank: int,
        max_d_conc: int,
        max_f_conc: int,
        hbm_kv_tokens: int,
    ) -> dict:
        """Plan safe role transition for an idle instance, draining live KV if required."""
        rank = int(rank)
        spec_k = int(self.switches.get("spec_num_draft_tokens", 3))
        graph_spec = self.cuda_graph_capture_spec(new_role, max_d_conc, max_f_conc, spec_k)

        if old_role == new_role:
            return {
                "allow": False,
                "migrations": [],
                "drop_live_kv": False,
                "reset_kv_pool": False,
                **graph_spec,
            }

        # Leaving D/F to become P requires migrating all live active and retained KV first.
        if old_role in ("D", "F") and new_role == "P":
            if in_transit_to_rank > 0:
                return {
                    "allow": False,
                    "migrations": [],
                    "drop_live_kv": False,
                    "reset_kv_pool": False,
                    **graph_spec,
                }
            room_conc = {
                dr: (max_f_conc if desired_roles[dr] == "F" else max_d_conc) - rank_conc[dr]
                for dr in range(self.n_ranks)
            }
            room_kv = {dr: hbm_kv_tokens - rank_kv[dr] for dr in range(self.n_ranks)}
            migrations = []
            for tid in list(rank_active_tids) + list(rank_retained_tids):
                need_kv = int(traj_kv_tokens.get(tid, 0))
                is_active = tid in rank_active_tids
                cands = [
                    dr for dr in range(self.n_ranks)
                    if dr != rank
                    and roles[dr] in ("D", "F")
                    and desired_roles[dr] in ("D", "F")
                    and room_kv[dr] >= need_kv
                    and (not is_active or room_conc[dr] > 0)
                ]
                if not cands:
                    return {
                        "allow": False,
                        "migrations": [],
                        "drop_live_kv": False,
                        "reset_kv_pool": False,
                        **graph_spec,
                    }
                cands.sort(key=lambda dr: (
                    0 if (dr // self.node_size) == (rank // self.node_size) else 1,
                    rank_conc[dr],
                    rank_kv[dr],
                    dr,
                ))
                dst = cands[0]
                migrations.append((int(tid), int(dst)))
                if is_active:
                    room_conc[dst] -= 1
                room_kv[dst] -= need_kv
            return {
                "allow": True,
                "migrations": migrations,
                "drop_live_kv": False,
                "reset_kv_pool": True,
                **graph_spec,
            }

        # Entering D or F from P: P holds no long-lived decode KV once idle.
        if old_role == "P" and new_role in ("D", "F"):
            if rank_active_tids or rank_retained_tids:
                return {
                    "allow": False,
                    "migrations": [],
                    "drop_live_kv": False,
                    "reset_kv_pool": False,
                    **graph_spec,
                }
            return {
                "allow": True,
                "migrations": [],
                "drop_live_kv": False,
                "reset_kv_pool": True,
                **graph_spec,
            }

        # Switching between D and F: enforce target concurrency limit.
        if old_role in ("D", "F") and new_role in ("D", "F"):
            total_active = len(rank_active_tids) + int(in_transit_to_rank)
            if new_role == "F" and total_active > max_f_conc:
                return {
                    "allow": False,
                    "migrations": [],
                    "drop_live_kv": False,
                    "reset_kv_pool": False,
                    **graph_spec,
                }
            return {
                "allow": True,
                "migrations": [],
                "drop_live_kv": False,
                "reset_kv_pool": False,
                **graph_spec,
            }

        return {
            "allow": False,
            "migrations": [],
            "drop_live_kv": False,
            "reset_kv_pool": False,
            **graph_spec,
        }
'''


PD_COORDINATOR_PY = '''\
"""Slime disaggregated P/D/F rollout coordinator (baseline static implementation).

Baseline behavior:
  - Fixed static P/D roles from switches.json (`initial_roles`).
  - FIFO prefill ordering.
  - Naive round-robin routing of prefill completions to decode ranks.
  - No dynamic role switching, no speculative `F` lane routing, no live KV
    migration, and no tool-wait PCIe KV offload (controlled by switches.json).
"""
from __future__ import annotations

from sglang.srt.disaggregation.role_switcher import RoleSwitcher


class PDCoordinator:
    """Online rollout coordinator across R disaggregated SGLang instances."""

    def __init__(
        self,
        n_ranks: int,
        node_size: int,
        switches: dict,
        hbm_kv_tokens: int,
        role_switcher: RoleSwitcher | None = None,
    ):
        self.n_ranks = int(n_ranks)
        self.node_size = max(1, int(node_size))
        self.switches = dict(switches)
        self.hbm_kv_tokens = int(hbm_kv_tokens)
        self.max_d_conc = int(switches.get("max_d_conc", 32))
        self.max_f_conc = int(switches.get("max_f_conc", 4))
        self.kv_offload_enabled = bool(switches.get("kv_offload_enabled", False))
        self.role_switcher = role_switcher or RoleSwitcher(self.n_ranks, self.node_size, self.switches)
        self.initial_roles = list(switches.get("initial_roles", ["P" if (r % self.node_size == 0) else "D" for r in range(self.n_ranks)]))
        self._rr_cursor = 0

    def plan_step(self, state: dict) -> dict:
        """Produce scheduling decisions using only arrival-time observable cluster state."""
        return {
            "roles": list(self.initial_roles),
            "prefill_order": list(state.get("prefill_q", [])),
            "route_fast": [],
            "route_target": {},
            "migrate_kv": [],
            "offload_tool_kv": self.kv_offload_enabled,
        }

    def select_prefill_destination(
        self,
        tid: int,
        src_rank: int,
        state: dict,
        traj_info: dict,
        want_fast: bool,
    ) -> int | None:
        """Naive round-robin selection among decode ranks with available concurrency and KV room."""
        roles = state["roles"]
        rank_conc = state["rank_conc"]
        rank_kv = state["rank_kv"]
        need_kv = int(traj_info["kv_tok"])

        d_ranks = [
            r for r in range(self.n_ranks)
            if roles[r] == "D"
            and rank_conc[r] < self.max_d_conc
            and rank_kv[r] + need_kv <= self.hbm_kv_tokens
        ]
        f_ranks = [
            r for r in range(self.n_ranks)
            if roles[r] == "F"
            and rank_conc[r] < self.max_f_conc
            and rank_kv[r] + need_kv <= self.hbm_kv_tokens
        ]

        pool = (f_ranks or d_ranks) if want_fast else (d_ranks or f_ranks)
        if not pool:
            return None
        chosen = pool[self._rr_cursor % len(pool)]
        self._rr_cursor += 1
        return int(chosen)
'''


def materialize_seed(dest_dir: Path | str, *, overwrite: bool = False) -> str:
    """Create the frozen `forge_pd_switch_seed/` tree at `dest_dir` and return its tree_digest."""
    root = Path(dest_dir)
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"Seed directory already exists: {root}")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    files = {
        "slime/__init__.py": "",
        "slime/rollout/__init__.py": "",
        "slime/rollout/pd_coordinator.py": PD_COORDINATOR_PY,
        "sglang/__init__.py": "",
        "sglang/srt/__init__.py": "",
        "sglang/srt/disaggregation/__init__.py": "",
        "sglang/srt/disaggregation/role_switcher.py": ROLE_SWITCHER_PY,
        "switches.json": json.dumps(DEFAULT_SWITCHES, indent=2, sort_keys=True) + "\n",
        "forge_pd_task.txt": FORGE_PD_TASK_TXT,
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    return tree_digest(root)


def make_workload(
    *,
    seed: int = 101,
    name: str = "public",
    n_groups: int = 20,
    group_size: int = 4,
    burst_mode: str = "waves",
    heavy_tail: float = 0.55,
    noise_sigma: float = 0.45,
    mtp_accept_mean: float = 2.0,
    n_ranks: int = 8,
    node_size: int = 4,
    hbm_cap_gib: float = 140.0,
    weight_gib: float = 70.0,
    kv_bytes_per_tok: int = 256 * 1024,
) -> bytes:
    """Generate a canonical serialized multi-turn agentic rollout workload (UTF-8 JSON bytes).

    Note: The serialized workload contains ground-truth turn lengths (`d_len`),
    tool latencies (`tool_ms`), and trajectory counts strictly for the TRUSTED
    CPU stepper and real-GPU harness. The trusted stepper NEVER exposes ground
    truth to the untrusted candidate coordinator.
    """
    rng = np.random.default_rng(int(seed))
    trajs = []
    tid = 0
    for g in range(int(n_groups)):
        if burst_mode == "waves":
            arr_ms = float((g // 4) * 320.0 + rng.uniform(0.0, 20.0))
        elif burst_mode == "front":
            arr_ms = float(rng.uniform(0.0, 30.0))
        else:
            arr_ms = float(g * 45.0 + rng.uniform(0.0, 15.0))
        for k in range(int(group_size)):
            is_tail = (k == group_size - 1) and (rng.random() < heavy_tail)
            n_turns = int(rng.integers(3, 6) if is_tail else rng.integers(1, 3))
            turns = []
            for t_i in range(n_turns):
                p_len = int(rng.integers(2048, 4608) if t_i == 0 else rng.integers(512, 1536))
                d_len = int(rng.integers(160, 384) if is_tail else rng.integers(48, 144))
                tool_ms = float(round(rng.uniform(35.0, 110.0) if is_tail else rng.uniform(10.0, 35.0), 3))
                turns.append({
                    "prompt_len": p_len,
                    "d_len": d_len,
                    "tool_ms": tool_ms,
                })
            # Overlapping lognormal noisy forecasts visible to the online coordinator.
            est_turns = round(
                max(1.0, n_turns * float(np.clip(np.exp(rng.normal(0.0, noise_sigma * 0.7)), 0.45, 2.2))),
                3,
            )
            est_d = round(
                max(16.0, float(np.mean([x["d_len"] for x in turns])) * float(np.clip(np.exp(rng.normal(0.0, noise_sigma)), 0.35, 2.8))),
                3,
            )
            est_tool_ms = round(
                max(5.0, float(np.mean([x["tool_ms"] for x in turns])) * float(np.clip(np.exp(rng.normal(0.0, noise_sigma * 0.8)), 0.40, 2.5))),
                3,
            )
            trajs.append({
                "tid": tid,
                "gid": g,
                "arr_us": round(arr_ms * 1000.0, 3),
                "turns": turns,
                "est_turns": est_turns,
                "est_d": est_d,
                "est_tool_ms": est_tool_ms,
            })
            tid += 1

    payload = {
        "schema": "forge_pd_workload_v1",
        "name": str(name),
        "seed": int(seed),
        "model": "Qwen3.5-35B-A3B",
        "n_ranks": int(n_ranks),
        "node_size": int(node_size),
        "n_groups": int(n_groups),
        "group_size": int(group_size),
        "mtp_accept_mean": float(mtp_accept_mean),
        "hbm_cap_gib": float(hbm_cap_gib),
        "weight_gib": float(weight_gib),
        "kv_bytes_per_tok": int(kv_bytes_per_tok),
        "trajs": trajs,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="Output directory for forge_pd_switch_seed/")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing seed directory")
    parser.add_argument("--write-workloads", type=Path, help="Optional directory to write public.json & holdout.json")
    args = parser.parse_args()

    digest = materialize_seed(args.dest, overwrite=args.overwrite)
    report = {"seed_dir": str(args.dest.resolve()), "seed_sha256": digest}

    if args.write_workloads is not None:
        args.write_workloads.mkdir(parents=True, exist_ok=True)
        pub = make_workload(seed=101, name="public_waves_heavy", n_groups=20, group_size=4, burst_mode="waves", heavy_tail=0.55)
        hold = make_workload(seed=202, name="holdout_front_heavy", n_groups=22, group_size=4, burst_mode="front", heavy_tail=0.65, noise_sigma=0.50)
        (args.write_workloads / "public.json").write_bytes(pub)
        (args.write_workloads / "holdout.json").write_bytes(hold)
        report["public_sha256"] = sha256(pub).hexdigest()
        report["holdout_sha256"] = sha256(hold).hexdigest()

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
