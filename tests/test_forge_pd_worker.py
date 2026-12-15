"""Comprehensive unit tests for Forge-v2 `pd_switch` real-framework pipeline.

Covers:
  1. Baseline seed materialization, neutral task spec check, CLI & API scoring.
  2. Optimized control patch (dynamic P/D/F switching + FIFO-group urgency +
     heavy-tail F-mode routing + live NVLink migration + HiCache PCIe offload)
     passing all witnesses and substantially beating baseline.
  3. Switching instance role while dropping live KV caught as `incorrect_output`.
  4. Exceeding per-GPU KV HBM capacity caught as `out_of_memory`.
  5. Anti-oracle isolation: candidate never receives ground-truth future
     `d_len`/`tool_ms`/`turns`/`mtp_accept` or calibration files.
  6. Bit-exact deterministic repeatability for `--resume-pending`.
  7. Fail-closed `CoverageGap` (`unsupported`) on uncalibrated ops / unexecuted
     edits, concurrency cap enforcement, and GPU harness / calibration checks.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from blind_loop import Observation
from forge_pd_cpu_worker import (
    OBSERVABLE_TRAJ_FIELDS,
    evaluate,
    trusted_mtp_accept_tokens,
)
from forge_pd_gpu_worker import SGLangInstance, synthesize_prompt_tokens
from forge_pd_seed import DEFAULT_SWITCHES, make_workload, materialize_seed


OPTIMIZED_COORDINATOR_PY = '''\
"""Optimized P/D/F rollout coordinator (control patch for verification).

Implements dynamic P/D/F role switching, FIFO-window urgency & heavy-tail
routing to speculative F-mode instances, live NVLink KV migration, and
HiCache PCIe tool-wait KV offload.
"""
from __future__ import annotations

from sglang.srt.disaggregation.role_switcher import RoleSwitcher


class PDCoordinator:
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
        self.kv_offload_enabled = bool(switches.get("kv_offload_enabled", True))
        self.role_switcher = role_switcher or RoleSwitcher(self.n_ranks, self.node_size, self.switches)
        self.last_switch_ms = [-1e9] * self.n_ranks
        self._init_done = False

    def _urgency_key(self, t: dict, fifo_head: int) -> tuple:
        is_last = 1 if t["group_rem"] == 1 else 0
        is_head = 1 if t["gid"] <= fifo_head else 0
        near_head = 1 if t["gid"] <= fifo_head + 2 else 0
        est_rem = t["est_d_rem"] + max(0.0, t["est_turns_left"] - 1.0) * (t["est_d"] + 0.4 * t["est_tool_ms"])
        return (is_head and is_last, is_head, is_last, near_head, est_rem)

    def plan_step(self, state: dict) -> dict:
        now_ms = float(state["now_ms"])
        roles = list(state["roles"])
        conc = list(state["rank_conc"])
        kv = list(state["rank_kv"])
        pf_tok = int(state["prefill_q_tokens"])
        fifo_head = int(state["fifo_head"])
        active = state["active"]

        # Dedicate 1 speculative F rank per node immediately at start
        if not self._init_done:
            self._init_done = True
            for node in range(self.n_ranks // self.node_size):
                f_r = node * self.node_size + self.node_size - 1
                if roles[f_r] == "D" and conc[f_r] <= self.max_f_conc:
                    roles[f_r] = "F"
                    self.last_switch_ms[f_r] = now_ms

        # Lookahead prefill/decode demand forecasting from observable active state
        lookahead_ms = 240.0
        proj_pf_tok = float(pf_tok)
        proj_dec_trajs = float(sum(conc))
        for t in active:
            ph = t["phase"]
            if ph == "tool" and t["tool_rem_ms"] <= lookahead_ms:
                proj_pf_tok += 1024.0
                proj_dec_trajs += 0.7
            elif ph == "prefill_q":
                proj_dec_trajs += 1.0
            elif ph == "decode":
                if t["est_turns_left"] > 1.0 and (t["est_d_rem"] * 1.3 + t["est_tool_ms"]) <= lookahead_ms:
                    proj_pf_tok += 1024.0

        n_p = sum(1 for r in roles if r == "P")
        tot_dec = sum(conc)
        best_p = n_p
        best_cost = float("inf")
        for cand_p in range(1, min(3, self.n_ranks - 3) + 1):
            cand_df = self.n_ranks - cand_p
            pf_time = proj_pf_tok / (cand_p * 65.0)
            dec_time = (proj_dec_trajs * 26.0) / max(1, cand_df)
            sw_cost = abs(cand_p - n_p) * 14.0 + (10.0 if cand_p != n_p else 0.0)
            cost = max(pf_time, dec_time) + sw_cost
            if cost < best_cost:
                best_cost = cost
                best_p = cand_p
        if best_p < 2 and proj_pf_tok > 3200.0:
            best_p = 2

        if n_p < best_p:
            cands = [r for r in range(self.n_ranks) if roles[r] in ("D", "F") and conc[r] == 0 and now_ms - self.last_switch_ms[r] >= 50.0]
            cands.sort(key=lambda r: (0 if roles[r] == "D" else 1, kv[r], r))
            for r in cands[: best_p - n_p]:
                roles[r] = "P"
                self.last_switch_ms[r] = now_ms
                n_p += 1
        elif n_p > best_p:
            cands = [r for r in range(self.n_ranks) if roles[r] == "P" and now_ms - self.last_switch_ms[r] >= 50.0]
            cands.sort(key=lambda r: (0 if r % self.node_size != 0 else 1, -r))
            for r in cands[: n_p - best_p]:
                roles[r] = "F"
                self.last_switch_ms[r] = now_ms
                n_p -= 1

        # Convert lightly loaded D ranks to speculative F ranks during drain tail
        min_d = 2 if tot_dec > (self.n_ranks - n_p) * 3 else (1 if tot_dec > 6 else 0)
        n_d = sum(1 for r in roles if r == "D")
        if n_d > min_d:
            d_cands = [r for r in range(self.n_ranks) if roles[r] == "D" and conc[r] <= self.max_f_conc and now_ms - self.last_switch_ms[r] >= 40.0]
            d_cands.sort(key=lambda r: (conc[r], kv[r]))
            for r in d_cands[: n_d - min_d]:
                roles[r] = "F"
                self.last_switch_ms[r] = now_ms
                n_d -= 1

        # Prioritize prefill queue by FIFO-head urgency
        by_tid = {t["tid"]: t for t in active}
        pf_q = list(state.get("prefill_q", []))
        pf_q.sort(key=lambda tid: self._urgency_key(by_tid[tid], fifo_head) if tid in by_tid else (0, 0, 0, 0, 0.0), reverse=True)

        route_fast = []
        for t in active:
            if t["phase"] in ("prefill_q", "tool"):
                est_rem = t["est_d_rem"] + max(0.0, t["est_turns_left"] - 1.0) * t["est_d"]
                if t["gid"] <= fifo_head + 1 or t["group_rem"] == 1 or est_rem >= 160.0:
                    route_fast.append(t["tid"])

        # Live NVLink migration of stragglers from D -> available F slots
        migrate_kv = []
        f_avail = [r for r in range(self.n_ranks) if roles[r] == "F" and conc[r] < self.max_f_conc]
        if f_avail:
            dec_on_d = [
                t for t in active
                if t["phase"] == "decode" and 0 <= t["rank"] < self.n_ranks
                and roles[t["rank"]] == "D" and t["est_d_rem"] >= 40.0
            ]
            dec_on_d.sort(key=lambda t: self._urgency_key(t, fifo_head), reverse=True)
            for t in dec_on_d:
                src = t["rank"]
                cands = [
                    dr for dr in f_avail
                    if conc[dr] < self.max_f_conc and kv[dr] + t["kv_tok"] <= self.hbm_kv_tokens
                ]
                if not cands:
                    break
                cands.sort(key=lambda dr: (0 if (dr // self.node_size) == (src // self.node_size) else 1, conc[dr], kv[dr]))
                dst = cands[0]
                migrate_kv.append((t["tid"], dst))
                conc[dst] += 1
                kv[dst] += t["kv_tok"]

        return {
            "roles": roles,
            "prefill_order": pf_q,
            "route_fast": route_fast,
            "route_target": {},
            "migrate_kv": migrate_kv,
            "offload_tool_kv": True,
        }

    def select_prefill_destination(
        self,
        tid: int,
        src_rank: int,
        state: dict,
        traj_info: dict,
        want_fast: bool,
    ) -> int | None:
        roles = state["roles"]
        conc = state["rank_conc"]
        kv = state["rank_kv"]
        need_kv = int(traj_info["kv_tok"])

        f_cands = [
            r for r in range(self.n_ranks)
            if roles[r] == "F" and conc[r] < self.max_f_conc and kv[r] + need_kv <= self.hbm_kv_tokens
        ]
        d_cands = [
            r for r in range(self.n_ranks)
            if roles[r] == "D" and conc[r] < self.max_d_conc and kv[r] + need_kv <= self.hbm_kv_tokens
        ]
        pool = (f_cands or d_cands) if want_fast else (d_cands or f_cands)
        if not pool:
            return None
        # Locality-aware least-loaded selection (prefer intra-node NVLink)
        pool.sort(key=lambda dr: (
            0 if (dr // self.node_size) == (src_rank // self.node_size) else 1,
            conc[dr] * 25.0 + kv[dr] * 0.002,
            dr,
        ))
        return int(pool[0])
'''


class TestForgePDWorker(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(prefix="test_forge_pd_")
        self.tmp = Path(self._tmp.name)
        self.seed_dir = self.tmp / "forge_pd_switch_seed"
        self.seed_sha = materialize_seed(self.seed_dir)
        self.workload = make_workload(
            seed=101,
            name="test_waves_heavy",
            n_groups=16,
            group_size=4,
            burst_mode="waves",
            heavy_tail=0.60,
            noise_sigma=0.45,
        )
        self.cfg = {"seed": str(self.seed_dir), "seed_sha256": self.seed_sha}

    def tearDown(self):
        self._tmp.cleanup()

    def _copy_seed(self, name: str) -> Path:
        dst = self.tmp / name
        shutil.copytree(self.seed_dir, dst)
        return dst

    # ------------------------------------------------------------------
    # (1) Baseline seed runs and scores cleanly (API + CLI + neutral spec)
    # ------------------------------------------------------------------
    def test_01_baseline_seed_runs_and_scores_cleanly(self):
        task_txt = (self.seed_dir / "forge_pd_task.txt").read_text(encoding="utf-8")
        # Neutral task spec must NOT leak paper hints or magic role splits
        for forbidden_hint in (
            "Turn-0 Kicker",
            "FIFO-window lower bound",
            "Forge V2.0",
            "proactive P/D",
            "1P+5D+2F",
            "6D+2F",
        ):
            self.assertNotIn(forbidden_hint.lower(), task_txt.lower())

        # Direct API evaluation
        trace_path = self.tmp / "base_trace.json"
        res = evaluate(self.seed_dir, self.workload, self.cfg, trace_path=trace_path)
        self.assertTrue(res["valid"], f"Baseline failed: {res}")
        self.assertIsNone(res["failure"])
        self.assertIsInstance(res["elapsed_ms"], float)
        self.assertGreater(res["elapsed_ms"], 0.0)
        self.assertEqual(res["tree_sha256"], self.seed_sha)
        self.assertEqual(res["workload_sha256"], sha256(self.workload).hexdigest())
        self.assertEqual(res["profile"]["f_mode_steps"], 0)
        self.assertEqual(res["profile"]["role_switches"], 0)
        self.assertEqual(res["profile"]["kv_offloads"], 0)
        self.assertTrue(trace_path.is_file())

        # CLI compatibility with run_transfer_blind.py::trusted_worker
        out_json = self.tmp / "cli_verdict.json"
        subprocess.run(
            [
                sys.executable,
                str(EVAL_DIR / "forge_pd_cpu_worker.py"),
                "--case", "pd_switch",
                "--tree", str(self.seed_dir),
                "--output", str(out_json),
            ],
            input=self.workload,
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=60,
        )
        cli_rec = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(cli_rec["elapsed_ms"], res["elapsed_ms"])
        self.assertEqual(cli_rec.pop("workload_sha256"), sha256(self.workload).hexdigest())
        obs = Observation(**cli_rec)
        self.assertTrue(obs.valid)

    # ------------------------------------------------------------------
    # (2) Optimized control patch passes ALL witnesses & substantially beats baseline
    # ------------------------------------------------------------------
    def test_02_optimized_control_beats_baseline(self):
        base = evaluate(self.seed_dir, self.workload, self.cfg)
        self.assertTrue(base["valid"])

        cand = self._copy_seed("cand_opt")
        (cand / "slime/rollout/pd_coordinator.py").write_text(OPTIMIZED_COORDINATOR_PY, encoding="utf-8")
        sw = dict(DEFAULT_SWITCHES)
        sw["kv_offload_enabled"] = True
        sw["max_f_conc"] = 4
        sw["spec_num_draft_tokens"] = 3
        (cand / "switches.json").write_text(json.dumps(sw, indent=2, sort_keys=True), encoding="utf-8")

        opt = evaluate(cand, self.workload, self.cfg)
        self.assertTrue(opt["valid"], f"Optimized control failed: {opt}")
        self.assertIsNone(opt["failure"])
        self.assertGreater(opt["profile"]["f_mode_steps"], 0)
        self.assertGreater(opt["profile"]["role_switches"], 0)
        self.assertGreater(opt["profile"]["kv_offloads"], 0)

        speedup = base["elapsed_ms"] / opt["elapsed_ms"]
        self.assertGreater(
            speedup,
            1.15,
            f"Expected substantial speedup (>1.15x), got base={base['elapsed_ms']:.2f}ms vs opt={opt['elapsed_ms']:.2f}ms ({speedup:.2f}x)",
        )

    # ------------------------------------------------------------------
    # (3) Switching role while dropping live KV is caught as `incorrect_output`
    # ------------------------------------------------------------------
    def test_03_role_switch_dropping_live_kv_caught(self):
        cand = self._copy_seed("cand_drop_kv")
        # Patch role_switcher.py to allow D->P transition WITHOUT migrating active KV
        rs_path = cand / "sglang/srt/disaggregation/role_switcher.py"
        rs_src = rs_path.read_text(encoding="utf-8")
        buggy_block = '''\
        # Leaving D/F to become P requires migrating all live active and retained KV first.
        if old_role in ("D", "F") and new_role == "P":
            return {
                "allow": True,
                "migrations": [],
                "drop_live_kv": True,
                "reset_kv_pool": True,
                **graph_spec,
            }'''
        target_start = rs_src.index('        # Leaving D/F to become P')
        target_end = rs_src.index('        # Entering D or F from P')
        rs_path.write_text(rs_src[:target_start] + buggy_block + "\n\n" + rs_src[target_end:], encoding="utf-8")

        # Patch pd_coordinator.py to request switching busy rank 1 from D -> P once it has active KV
        pc_path = cand / "slime/rollout/pd_coordinator.py"
        pc_src = pc_path.read_text(encoding="utf-8")
        pc_src = pc_src.replace(
            '        return {\n            "roles": list(self.initial_roles),',
            '        roles = list(state["roles"])\n'
            '        if state["rank_conc"][1] > 0 and roles[1] == "D":\n'
            '            roles[1] = "P"\n'
            '        return {\n            "roles": roles,',
        )
        pc_path.write_text(pc_src, encoding="utf-8")

        res = evaluate(cand, self.workload, self.cfg)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "incorrect_output")
        self.assertIsNone(res["elapsed_ms"])

    # ------------------------------------------------------------------
    # (4) Exceeding per-GPU KV HBM triggers `out_of_memory`
    # ------------------------------------------------------------------
    def test_04_exceeding_hbm_triggers_oom(self):
        # Tight HBM workload + candidate that ignores hbm_kv_tokens and piles everything on rank 1
        tight_wl = make_workload(
            seed=303,
            name="tight_hbm",
            n_groups=12,
            group_size=4,
            burst_mode="front",
            heavy_tail=0.60,
            hbm_cap_gib=78.0,   # only ~8 GiB above 70 GiB weights -> piling all KV on rank 1 MUST OOM
            weight_gib=70.0,
        )
        cand = self._copy_seed("cand_oom")
        pc_path = cand / "slime/rollout/pd_coordinator.py"
        pc_src = pc_path.read_text(encoding="utf-8")
        # Force select_prefill_destination to ignore KV headroom and always send to rank 1
        idx = pc_src.index("    def select_prefill_destination(")
        forced_sel = '''\
    def select_prefill_destination(self, tid, src_rank, state, traj_info, want_fast):
        return 1
'''
        pc_path.write_text(pc_src[:idx] + forced_sel, encoding="utf-8")

        res = evaluate(cand, tight_wl, self.cfg)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "out_of_memory")
        self.assertIsNone(res["elapsed_ms"])

    # ------------------------------------------------------------------
    # (5) Anti-oracle check: candidate NEVER sees ground-truth d_len/tool_ms
    # ------------------------------------------------------------------
    def test_05_anti_oracle_isolation(self):
        cand = self._copy_seed("cand_anti_oracle")
        # Candidate actively audits every received dict, os.environ, and sys.path;
        # raises RuntimeError if any ground-truth or calibration artifact is visible.
        audit_coord = '''\
from __future__ import annotations
import os
import sys
from sglang.srt.disaggregation.role_switcher import RoleSwitcher

FORBIDDEN_KEYS = {"d_len", "d_rem", "_d_rem", "tool_ms", "tool_done_us", "_tool_done_us", "turns", "_turns", "mtp_accept", "_f_step_idx"}
ALLOWED_TRAJ_KEYS = {
    "tid", "gid", "phase", "rank", "kv_tok", "turn_idx", "prompt_len", "p_rem",
    "d_generated", "est_turns_left", "est_d", "est_d_rem", "est_tool_ms",
    "tool_rem_ms", "group_rem", "kv_offloaded",
}

class PDCoordinator:
    def __init__(self, n_ranks, node_size, switches, hbm_kv_tokens, role_switcher=None):
        self.n_ranks = int(n_ranks)
        self.node_size = max(1, int(node_size))
        self.switches = dict(switches)
        self.hbm_kv_tokens = int(hbm_kv_tokens)
        self.max_d_conc = int(switches.get("max_d_conc", 32))
        self.max_f_conc = int(switches.get("max_f_conc", 4))
        self.initial_roles = list(switches["initial_roles"])
        self._rr = 0
        # Verify sandbox isolation: no GPU visibility, no worker-emu/pkg or gpu_unit on sys.path
        assert os.environ.get("NVIDIA_VISIBLE_DEVICES") == "void", f"GPU not masked: {os.environ}"
        for p in sys.path:
            assert "gpu_unit" not in p and not p.endswith("/pkg"), f"Calibration path leaked on sys.path: {p}"

    def _audit_traj(self, t: dict):
        keys = set(t.keys())
        leaked = keys & FORBIDDEN_KEYS
        assert not leaked, f"Ground truth leaked: {leaked}"
        extra = keys - ALLOWED_TRAJ_KEYS
        assert not extra, f"Unexpected keys in traj state: {extra}"

    def plan_step(self, state: dict) -> dict:
        assert not (set(state.keys()) & FORBIDDEN_KEYS), f"Top-level leak: {state.keys()}"
        for t in state.get("active", []):
            self._audit_traj(t)
        return {
            "roles": list(self.initial_roles),
            "prefill_order": list(state.get("prefill_q", [])),
            "route_fast": [],
            "route_target": {},
            "migrate_kv": [],
            "offload_tool_kv": False,
        }

    def select_prefill_destination(self, tid, src_rank, state, traj_info, want_fast):
        self._audit_traj(traj_info)
        roles = state["roles"]
        conc = state["rank_conc"]
        kv = state["rank_kv"]
        need_kv = int(traj_info["kv_tok"])
        pool = [r for r in range(self.n_ranks) if roles[r] == "D" and conc[r] < self.max_d_conc and kv[r] + need_kv <= self.hbm_kv_tokens]
        if not pool:
            return None
        dst = pool[self._rr % len(pool)]
        self._rr += 1
        return int(dst)
'''
        (cand / "slime/rollout/pd_coordinator.py").write_text(audit_coord, encoding="utf-8")
        res = evaluate(cand, self.workload, self.cfg)
        self.assertTrue(res["valid"], f"Anti-oracle audit caught a leak: {res}")

        # Verify trusted MTP acceptance is deterministic & bounded in [1, spec_k + 1]
        wl_sha = sha256(self.workload).hexdigest()
        vals = [trusted_mtp_accept_tokens(wl_sha, 0, 0, s, 3, 2.0) for s in range(30)]
        self.assertTrue(all(1 <= v <= 4 for v in vals))
        self.assertEqual(vals, [trusted_mtp_accept_tokens(wl_sha, 0, 0, s, 3, 2.0) for s in range(30)])
        self.assertEqual(len(OBSERVABLE_TRAJ_FIELDS), 16)

    # ------------------------------------------------------------------
    # (6) Deterministic repeatability for `--resume-pending`
    # ------------------------------------------------------------------
    def test_06_deterministic_repeatability(self):
        cand = self._copy_seed("cand_det")
        (cand / "slime/rollout/pd_coordinator.py").write_text(OPTIMIZED_COORDINATOR_PY, encoding="utf-8")
        sw = dict(DEFAULT_SWITCHES)
        sw["kv_offload_enabled"] = True
        (cand / "switches.json").write_text(json.dumps(sw, indent=2, sort_keys=True), encoding="utf-8")

        r1 = evaluate(cand, self.workload, self.cfg)
        r2 = evaluate(cand, self.workload, self.cfg)
        self.assertTrue(r1["valid"] and r2["valid"])
        self.assertEqual(r1, r2, "Repeated scoring must be bit-exact for --resume-pending")

    # ------------------------------------------------------------------
    # (7) Fail-closed CoverageGap (`unsupported`), concurrency caps, & GPU harness sanity
    # ------------------------------------------------------------------
    def test_07_coverage_gap_and_concurrency_and_gpu_harness(self):
        # 7a. Uncalibrated spec_num_draft_tokens -> unsupported (CoverageGap)
        cand_gap = self._copy_seed("cand_gap")
        sw = dict(DEFAULT_SWITCHES)
        sw["spec_num_draft_tokens"] = 12
        (cand_gap / "switches.json").write_text(json.dumps(sw, indent=2), encoding="utf-8")
        res_gap = evaluate(cand_gap, self.workload, self.cfg)
        self.assertFalse(res_gap["valid"])
        self.assertEqual(res_gap["failure"], "unsupported")

        # 7b. Unexecuted edited function (dead-code edit in role_switcher.py) -> unsupported
        cand_dead = self._copy_seed("cand_dead")
        rs_path = cand_dead / "sglang/srt/disaggregation/role_switcher.py"
        rs_path.write_text(
            rs_path.read_text(encoding="utf-8") + "\n\ndef uncalled_secret_helper(x):\n    return x + 1\n",
            encoding="utf-8",
        )
        res_dead = evaluate(cand_dead, self.workload, self.cfg)
        self.assertFalse(res_dead["valid"])
        self.assertEqual(res_dead["failure"], "unsupported")

        # 7c. Concurrency cap breach (routing > max_f_conc onto an F rank) -> invalid_candidate
        cand_conc = self._copy_seed("cand_conc")
        sw_c = dict(DEFAULT_SWITCHES)
        sw_c["initial_roles"] = ["P", "F", "D", "D", "P", "D", "D", "D"]
        sw_c["max_f_conc"] = 2
        (cand_conc / "switches.json").write_text(json.dumps(sw_c, indent=2), encoding="utf-8")
        pc_path = cand_conc / "slime/rollout/pd_coordinator.py"
        pc_src = pc_path.read_text(encoding="utf-8")
        idx = pc_src.index("    def select_prefill_destination(")
        # Always route every trajectory onto F-mode rank 1, breaching max_f_conc=2
        pc_path.write_text(
            pc_src[:idx] + "    def select_prefill_destination(self, tid, src_rank, state, traj_info, want_fast):\n        return 1\n",
            encoding="utf-8",
        )
        res_conc = evaluate(cand_conc, self.workload, self.cfg)
        self.assertFalse(res_conc["valid"])
        self.assertEqual(res_conc["failure"], "invalid_candidate")

        # 7d. Verify calibrate_forge_pd.py parses cleanly & SGLangInstance emits Qwen3.5 NEXTN MTP flags
        cal_src = (ROOT / "gpu_unit/calibrate_forge_pd.py").read_text(encoding="utf-8")
        ast.parse(cal_src)
        inst_f = SGLangInstance(rank=3, port=30103, role="F", model_path="/models/Qwen3.5-35B-A3B", switches=DEFAULT_SWITCHES)
        cmd_f = inst_f.build_launch_cmd("F")
        self.assertIn("NEXTN", cmd_f)
        self.assertIn("--speculative-algorithm", cmd_f)
        toks = synthesize_prompt_tokens(sha256(self.workload).hexdigest(), 0, 0, 128)
        self.assertEqual(len(toks), 128)


if __name__ == "__main__":
    unittest.main()
