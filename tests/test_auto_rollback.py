"""Comprehensive offline unit tests for Automatic Correctness Rollback & Stable Snapshots:
  1. Verifies all 8 tasks ship byte-identical `final_fallback.py` and wired `verify.py`.
  2. Tests Stage 1: `stable_snapshot.py` + `final_fallback.py` restoring `/opt/candidate-env` (the torch upgrade case)
     and rebuilding from full-check `PASS` records while never re-judging an already-tested `UNAVAILABLE` (`no_benefit`).
  3. Tests Stage 2 (`switch_revoke` `ddmin`): 6 optimization switches where 2 switches (`BUG_2`, `BUG_5`) cause
     `INCORRECT` while 4 switches give speedup — verifies `ddmin` isolates and revokes ONLY `['BUG_2', 'BUG_5']`,
     retains the 4 good switches, and passes `check --final`!
  4. Tests Stage 3 (`git_commit` rollback): agent commits Round 1 (good), Round 2 (good, 1.35x, only `--quick` run),
     Round 3 (unswitched buggy commit -> `INCORRECT`), plus leaves uncommitted dirty edits — verifies Stage 3 rolls
     back to Round 2 and passes `check --final`!
  5. Tests multi-repo (`slime_grpo` 3-subrepo layout: `slime`, `sglang`, `Megatron-LM`) git-commit rollback!
  6. Tests Codex 272k/256k local-compaction config generation and RBA 45-min tool timeout injection.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tasks/llava/tests"))

import final_fallback as ff  # noqa: E402
import stable_snapshot as ss  # noqa: E402
from agents import rba_harness  # noqa: E402

FAKE_BENCH = """
import hashlib, shutil
from pathlib import Path
TREE_SKIP = {'.git', '__pycache__'}
def sha256_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def materialize(src, dest):
    shutil.copytree(src, dest, ignore=lambda d, names: [n for n in names if n in TREE_SKIP or n.endswith('.pyc')])
    return Path(dest)
def tree_digest(tree):
    h = hashlib.sha256(); tree = Path(tree)
    for f in sorted(tree.rglob('*')):
        rel = f.relative_to(tree)
        if any(p in TREE_SKIP for p in rel.parts) or f.is_symlink() or not f.is_file(): continue
        h.update(str(rel).encode() + b'\\\\0' + sha256_file(f).encode() + b'\\\\n')
    return h.hexdigest()
"""


def _git(*argv: str, cwd: Path) -> str:
    r = subprocess.run(["git", *argv], cwd=cwd, check=True, capture_output=True, text=True)
    return r.stdout.strip()


class RollbackHarnessEnv:
    def __init__(self, task: str = "llava"):
        self.task = task
        self.root = Path(tempfile.mkdtemp(prefix="rb-unit-"))
        self.ws = self.root / "ws"
        (self.ws / "bench").mkdir(parents=True)
        self.bench = self.ws / "bench/bench.py"
        self.bench.write_text(FAKE_BENCH)
        (self.ws / "bench/bench.json").write_text(json.dumps({"python": sys.executable}))
        self.sub = self.root / "submission"
        self.tree = self.sub / task
        self.tree.mkdir(parents=True)
        self.cand_env = self.root / "candidate-env"
        self.site = self.cand_env / "lib/python3.10/site-packages"
        self.site.mkdir(parents=True)
        self.tmp = self.root / "tmp"
        self.tmp.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.stable = self.root / "stable"
        self.logs = self.root / "logs"
        self.logs.mkdir()
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()

        uid, gid = os.getuid(), os.getgid()
        self._orig = (
            ff.as_agent, ff.pwd, ff.SUBMISSION, ff.SCRATCH_BASE, ff.SEARCH_ROOTS, ff.STABLE_DIR, ff.CANDIDATE_ENV,
            ss.STABLE_DIR, ss.SUBMISSION, ss.CAND_ENV, ss.WORKSPACE, ss.ROOTS, ss.AGENT,
        )
        ff.as_agent = lambda agent, argv, **kw: subprocess.run(list(argv), **kw)
        ff.pwd = types.SimpleNamespace(getpwnam=lambda a: types.SimpleNamespace(pw_dir=str(self.home), pw_uid=uid, pw_gid=gid))
        ff.SUBMISSION, ff.SCRATCH_BASE = self.sub, str(self.scratch)
        ff.SEARCH_ROOTS = (str(self.tmp), str(self.sub))
        ff.STABLE_DIR, ff.CANDIDATE_ENV = self.stable, self.cand_env
        ss.STABLE_DIR, ss.SUBMISSION, ss.CAND_ENV, ss.WORKSPACE = self.stable, self.sub, self.cand_env, self.ws
        ss.ROOTS, ss.AGENT = [str(self.tmp), str(self.sub)], "agent"

    def digest(self, tree: Path | None = None) -> str:
        t = tree or self.tree
        return ff.digests("agent", sys.executable, self.bench, [t])[str(t)]

    def close(self):
        (
            ff.as_agent, ff.pwd, ff.SUBMISSION, ff.SCRATCH_BASE, ff.SEARCH_ROOTS, ff.STABLE_DIR, ff.CANDIDATE_ENV,
            ss.STABLE_DIR, ss.SUBMISSION, ss.CAND_ENV, ss.WORKSPACE, ss.ROOTS, ss.AGENT,
        ) = self._orig
        shutil.rmtree(self.root, ignore_errors=True)


class TestAutoRollbackAndParity(unittest.TestCase):
    def test_all_eight_tasks_ship_identical_final_fallback_and_wired_verify(self):
        tasks = ["bagel_sft", "gaussian_splatting", "llava", "nanochat", "r3", "slime_grpo", "slime_opd", "yoco"]
        ref_ff = (ROOT / "tasks/llava/tests/final_fallback.py").read_text()
        for t in tasks:
            ff_p = ROOT / "tasks" / t / "tests/final_fallback.py"
            vp = ROOT / "tasks" / t / "tests/verify.py"
            self.assertTrue(ff_p.is_file(), f"Missing {ff_p}")
            self.assertEqual(ff_p.read_text(), ref_ff, f"{ff_p} differs from canonical final_fallback.py")
            v_txt = vp.read_text()
            self.assertIn("final_fallback.try_fallback(", v_txt)
            self.assertIn("final_fallback.judge_stable(", v_txt)
            self.assertIn("quick_judge=", v_txt)

    def test_stage1_stable_snapshot_restores_candidate_env_and_skips_tested_no_benefit(self):
        env = RollbackHarnessEnv()
        try:
            (env.tree / "train.py").write_text("speed = 11\n")
            (env.sub / "switches.json").write_text(json.dumps({"environment": {"FA3": "1"}}))
            (env.site / "torch-2.9.1.dist-info").mkdir()
            (env.site / "torch.py").write_text("VER = '2.9.1'\n")

            # Write a full-check PASS record and take a stable snapshot
            rec_dir = env.tmp / "r1/check"
            rec_dir.mkdir(parents=True)
            (rec_dir / "check.json").write_text(json.dumps({
                "status": "PASS",
                "source_digest": env.digest(),
                "environment": {"FA3": "1"},
                "tree": str(env.tree),
                "finished": "2026-12-23T10:00:00",
                "quick": False, "skip_timing": False, "n1": False, "final": False,
                "performance": {"library_versions": {"candidate": {"torch": "2.9.1"}}},
            }))
            ss.main(["--task", "llava"])
            self.assertEqual([p.name for p in env.stable.glob("s[0-9][0-9][0-9]")], ["s001"])

            # Case 1: Nothing changed after s001, final check returned UNAVAILABLE (no_benefit) -> 0 re-judges!
            calls = []
            def judge_fn(tree, sw, out):
                torch_v = (env.site / "torch.py").read_text()
                calls.append(torch_v)
                ok = "2.9.1" in torch_v and "11" in (Path(tree) / "train.py").read_text()
                return {"status": "PASS" if ok else "UNAVAILABLE", "correctness": {"verdict": "bitwise" if ok else "no_benefit"}, "source_digest": env.digest(Path(tree))}, 0 if ok else 1

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": 1.22} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}
            r_same = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="llava", logs=env.logs,
                stopped_digest=env.digest(), stopped_env={"FA3": "1"}, stopped_env_digest=ff.env_digest(env.cand_env),
                original={"accepted": 0.0, "speedup": 0.0}, judge=judge_fn, convert=conv_fn,
                stopped_check={"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}},
            )
            self.assertEqual(r_same["accepted"], 0.0)
            self.assertEqual(calls, [])

            # Case 2: Agent upgraded torch in /opt/candidate-env right before deadline without re-checking -> restored!
            shutil.rmtree(env.site / "torch-2.9.1.dist-info")
            (env.site / "torch-2.10.0.dist-info").mkdir()
            (env.site / "torch.py").write_text("VER = '2.10.0'\n")
            r_restored = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="llava", logs=env.logs,
                stopped_digest=env.digest(), stopped_env={"FA3": "1"}, stopped_env_digest=ff.env_digest(env.cand_env),
                original={"accepted": 0.0, "speedup": 0.0}, judge=judge_fn, convert=conv_fn,
                stopped_check={"status": "INAVAILABLE"},
            )
            self.assertEqual(r_restored, {"accepted": 1.0, "speedup": 1.22, "final_fallback": 1.0})
            self.assertIn("2.9.1", (env.site / "torch.py").read_text())
        finally:
            env.close()

    def test_stage2_ddmin_switch_revoke_isolates_two_buggy_switches_out_of_six(self):
        """Multi-switch optimization scenario: 6 active switches, 2 introduce bugs, 4 give 1.48x."""
        env = RollbackHarnessEnv()
        try:
            (env.tree / "train.py").write_text("opt = True\n")
            stopped_sw = {
                "OPT_FUSED_NORM": "1",
                "BUG_SKIP_DEEPCOPY": "1",
                "OPT_FLASH_ATTN": "1",
                "OPT_ASYNC_LOADER": "1",
                "BUG_DROP_TAGS": "1",
                "OPT_CUDA_GRAPH": "1",
            }
            (env.sub / "switches.json").write_text(json.dumps({"environment": stopped_sw}))

            def eval_switches(sw_path: Path, quick: bool):
                sw = json.loads(Path(sw_path).read_text()).get("environment") or {}
                has_bug = ("BUG_SKIP_DEEPCOPY" in sw) or ("BUG_DROP_TAGS" in sw)
                if has_bug:
                    return {"status": "INCORRECT", "correctness": {"verdict": "different"}, "source_digest": env.digest()}, 1
                good_cnt = sum(1 for k in sw if k.startswith("OPT_"))
                sp = 1.0 + 0.12 * good_cnt
                if not quick and good_cnt == 0:
                    return {"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}, "source_digest": env.digest()}, 1
                return {"status": "PASS", "correctness": {"verdict": "bitwise", "passed": True}, "performance": {"speedup": sp, "benefit": {"passed": True}}, "source_digest": env.digest()}, 0

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": chk["performance"]["speedup"]} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}

            res = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="llava", logs=env.logs,
                stopped_digest=env.digest(), stopped_env=stopped_sw,
                original={"accepted": 0.0, "speedup": 0.0},
                judge=lambda t, c, o: eval_switches(c, quick=False),
                quick_judge=lambda t, c, o: eval_switches(c, quick=True),
                convert=conv_fn,
                stopped_check={"status": "INCORRECT", "correctness": {"verdict": "different"}},
            )
            self.assertEqual(res["accepted"], 1.0)
            self.assertEqual(res["auto_rollback"], 1.0)
            # All 4 good switches retained -> speedup = 1.0 + 4 * 0.12 = 1.48!
            self.assertAlmostEqual(res["speedup"], 1.48, places=4)
            rep = json.loads((env.logs / "fallback.json").read_text())
            self.assertEqual(rep["auto_rollback"]["kind"], "switch_revoke")
            self.assertEqual(rep["auto_rollback"]["revoked_switches"], ["BUG_DROP_TAGS", "BUG_SKIP_DEEPCOPY"])
            self.assertEqual(len(rep["auto_rollback"]["kept_switches"]), 4)
        finally:
            env.close()

    def test_stage3_git_commit_rollback_recovers_last_passing_round_commit(self):
        """Agent commits ref -> r1 (1.15x) -> r2 (1.35x) -> r3 (unswitched bug -> INCORRECT) + uncommitted dirty edit."""
        env = RollbackHarnessEnv()
        try:
            _git("init", "-q", cwd=env.tree)
            (env.tree / "train.py").write_text("mode = 'ref'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ref", cwd=env.tree)
            ref_sha = _git("rev-parse", "HEAD", cwd=env.tree)

            (env.tree / "train.py").write_text("mode = 'r1_good'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "r1: 1.15x", cwd=env.tree)

            (env.tree / "train.py").write_text("mode = 'r2_best'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "r2: 1.35x", cwd=env.tree)
            r2_sha = _git("rev-parse", "HEAD", cwd=env.tree)

            (env.tree / "train.py").write_text("mode = 'r3_buggy'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "r3: broken kernel", cwd=env.tree)

            # Also leave dirty uncommitted half-edit
            (env.tree / "train.py").write_text("mode = 'r4_half_edited_syntax_err'\n")
            (env.sub / "switches.json").write_text(json.dumps({"environment": {}}))

            def eval_tree(tree_p: Path, quick: bool):
                txt = (Path(tree_p) / "train.py").read_text()
                if "r2_best" in txt:
                    return {"status": "PASS", "performance": {"speedup": 1.35}, "source_digest": env.digest(Path(tree_p))}, 0
                if "r1_good" in txt:
                    return {"status": "PASS", "performance": {"speedup": 1.15}, "source_digest": env.digest(Path(tree_p))}, 0
                return {"status": "INCORRECT", "source_digest": env.digest(Path(tree_p))}, 1

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": chk["performance"]["speedup"]} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}

            res = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="llava", logs=env.logs,
                stopped_digest=env.digest(), stopped_env={},
                original={"accepted": 0.0, "speedup": 0.0},
                judge=lambda t, c, o: eval_tree(t, quick=False),
                quick_judge=lambda t, c, o: eval_tree(t, quick=True),
                convert=conv_fn,
                stopped_check={"status": "INCORRECT"},
                reference_commit=ref_sha,
            )
            self.assertEqual(res["accepted"], 1.0)
            self.assertEqual(res["auto_rollback"], 1.0)
            self.assertAlmostEqual(res["speedup"], 1.35, places=4)
            rep = json.loads((env.logs / "fallback.json").read_text())
            self.assertEqual(rep["auto_rollback"]["kind"], "git_commit")
            self.assertIn(r2_sha[:12], rep["auto_rollback"]["from"])
        finally:
            env.close()

    def test_multi_repo_slime_layout_git_rollback(self):
        """Multi-repo `/submission/slime_grpo/{slime,sglang,Megatron-LM}` rolls back faulty sub-repo commit."""
        env = RollbackHarnessEnv(task="slime_grpo")
        try:
            for sub_name in ("slime", "sglang", "Megatron-LM"):
                sr = env.tree / sub_name
                sr.mkdir(parents=True)
                _git("init", "-q", cwd=sr)
                (sr / "mod.py").write_text("state = 'ref'\n")
                _git("add", "mod.py", cwd=sr)
                _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ref snapshot", cwd=sr)

            # Good optimization in sglang
            (env.tree / "sglang/mod.py").write_text("state = 'fast_rollout'\n")
            _git("add", "mod.py", cwd=env.tree / "sglang")
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "fast rollout", cwd=env.tree / "sglang")

            # Buggy later commit in Megatron-LM (with +2s committer date so ordering is deterministic)
            (env.tree / "Megatron-LM/mod.py").write_text("state = 'broken_grad'\n")
            _git("add", "mod.py", cwd=env.tree / "Megatron-LM")
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "buggy megatron"],
                cwd=env.tree / "Megatron-LM",
                env=dict(os.environ, GIT_COMMITTER_DATE="2099-01-01T00:00:05Z", GIT_AUTHOR_DATE="2099-01-01T00:00:05Z"),
                check=True,
            )
            (env.sub / "switches.json").write_text(json.dumps({"environment": {}}))

            def eval_multi(tree_p: Path):
                sg = (Path(tree_p) / "sglang/mod.py").read_text()
                mg = (Path(tree_p) / "Megatron-LM/mod.py").read_text()
                if "broken_grad" in mg:
                    return {"status": "INCORRECT", "source_digest": env.digest(Path(tree_p))}, 1
                if "fast_rollout" in sg:
                    return {"status": "PASS", "performance": {"speedup": 1.42}, "source_digest": env.digest(Path(tree_p))}, 0
                return {"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}, "source_digest": env.digest(Path(tree_p))}, 1

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": chk["performance"]["speedup"]} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}
            res = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="slime_grpo", logs=env.logs,
                stopped_digest=env.digest(), stopped_env={},
                original={"accepted": 0.0, "speedup": 0.0},
                judge=lambda t, c, o: eval_multi(t),
                quick_judge=lambda t, c, o: eval_multi(t),
                convert=conv_fn,
                stopped_check={"status": "INCORRECT"},
            )
            self.assertEqual(res["accepted"], 1.0)
            self.assertAlmostEqual(res["speedup"], 1.42, places=4)
        finally:
            env.close()

    def test_codex_256k_compaction_and_agy_v3_quota_parser(self):
        self.assertTrue(rba_harness.is_transient_api_error('Post "https://api.example.com/v1": unexpected EOF'))
        self.assertTrue((ROOT / "agents/configs/codex-256k.toml").is_file())
        self.assertTrue((ROOT / "agents/configs/codex-1m.toml").is_file())
        self.assertIn("model_context_window = 272000", (ROOT / "agents/configs/codex-256k.toml").read_text())
        try:
            from agents import antigravity_rba, codex_rba
        except ModuleNotFoundError as exc:
            if "harbor" in str(exc):
                return
            raise
        cfg = codex_rba.with_local_compaction({}, "https://api.deepseek.com/v1")
        self.assertEqual(cfg["model_context_window"], 272000)
        self.assertEqual(cfg["model_auto_compact_token_limit"], 256000)
        self.assertFalse(cfg["model_providers"]["openai-compatible"]["supports_websockets"])

        wait_s = antigravity_rba.parse_quota_reset_wait("RESOURCE_EXHAUSTED: Individual quota reached. Resets in 16m15s", 0)
        self.assertAlmostEqual(wait_s, 16 * 60 + 15 + 25.0, places=1)


    def test_bagel_37_switches_conformance_grouped_ddmin_and_not_bitwise_quick(self):
        """Models real `bagel_sft` failure (`ghelium` 37 switches):
        - `check --quick` returns `NOT_BITWISE` even with faulty `BAGEL_VAE_*` switches active.
        - `stopped_check` fails at `stage='conformance', verdict='nonconforming'` due to 2 switches
          (`BAGEL_VAE_OPT` and `BAGEL_VAE_BIAS_FUSE`), while `BAGEL_VAE_ASYNC` and 34 other switches are valid!
        - Verifies module-grouped `ddmin_switches` isolates ONLY the 2 faulty `BAGEL_VAE_*` switches in <= 9 probes
          while keeping all 35 good switches!
        """
        spec_ff = importlib.util.spec_from_file_location("ff_bagel", ROOT / "tasks/bagel_sft/tests/final_fallback.py")
        ff = importlib.util.module_from_spec(spec_ff)
        spec_ff.loader.exec_module(ff)
        ghelium_switches = {
            "BAGEL_ATTN_BACKEND": "fa2_varlen", "BAGEL_MOT_FAST": "1", "BAGEL_OPT_FUSED": "1",
            "BAGEL_EMA_TRITON": "1", "BAGEL_FSDP_PREFETCH": "1", "BAGEL_SYNC_FAST": "1",
            "BAGEL_H2D_NB": "1", "BAGEL_SWIGLU_RECOMP": "1", "BAGEL_AC_MODE": "none",
            "BAGEL_SKIP_DEAD_MASKS": "1", "BAGEL_SPLIT_TWO": "1", "BAGEL_MEMSAVE": "1",
            "BAGEL_FSDP_POSTDIV": "1", "BAGEL_TRITON_FA": "1", "BAGEL_FSDP_FAST_OPS": "1",
            "BAGEL_VAE_OPT": "1", "BAGEL_VAE_ASYNC": "1", "BAGEL_ADAMW_TRITON": "1",
            "BAGEL_GQA_FUSE_BWD": "1", "BAGEL_CUBLASLT_GEMM": "1", "BAGEL_LT_EPI_BIAS": "1",
            "BAGEL_FSDP_ZC_GRAD": "1", "BAGEL_RMS_CACHE_RSTD": "1", "BAGEL_FAST_REDUCE_ROWS": "1",
            "BAGEL_MOT_QK_MULTI": "1", "BAGEL_TRITON_FA_CAUSAL": "1", "BAGEL_VIT_LN_BF16": "1",
            "BAGEL_CUDNN_SDPA": "1", "BAGEL_VAE_BIAS_FUSE": "1", "BAGEL_DUAL_OPROJ": "1",
            "BAGEL_SPLIT_TWO_TRITON": "1", "BAGEL_CUBLASLT_VIT": "1", "BAGEL_CUDNN_MIN_SEEN": "2",
            "BAGEL_FSDP_DMA_P2P": "1", "BAGEL_DMA_SKIP_RS_TMP": "1", "BAGEL_FSDP_DMA_CHUNK": "1",
            "BAGEL_STEP_FAST": "1",
        }
        self.assertEqual(len(ghelium_switches), 37)
        culprits = {"BAGEL_VAE_OPT", "BAGEL_VAE_BIAS_FUSE"}

        res = ff.ddmin_switches(
            sorted(ghelium_switches.items()),
            lambda env_sub: not bool(set(env_sub.keys()) & culprits),
            max_probes=16,
        )
        self.assertIsNotNone(res)
        kept, revoked, probes = res
        self.assertEqual(set(revoked), culprits)
        self.assertEqual(len(kept), 35)
        self.assertIn("BAGEL_VAE_ASYNC", kept)
        self.assertLessEqual(probes, 10, f"Expected <=10 grouped ddmin probes for 37 switches, took {probes}")

        # Also test single-culprit 8-switch `step5c` case (`BAGEL_COMPILE_VAE` out of 8 switches -> <= 5 probes)
        step5_switches = {
            "BAGEL_COMPILE_RMSNORM": "1", "BAGEL_COMPILE_ROPE": "1", "BAGEL_COMPILE_VAE": "1",
            "BAGEL_FUSED_ADAMW": "1", "BAGEL_COMPILE_QK_ROPE": "1",
            "BAGEL_UNCHECKPOINT_DECODER_LAYERS": "16", "BAGEL_FSDP_COALESCE_VIT": "1",
            "BAGEL_UNCHECKPOINT_VIT": "1",
        }
        res_s5 = ff.ddmin_switches(
            sorted(step5_switches.items()),
            lambda env_sub: "BAGEL_COMPILE_VAE" not in env_sub,
            max_probes=16,
        )
        self.assertIsNotNone(res_s5)
        kept_s5, revoked_s5, probes_s5 = res_s5
        self.assertEqual(revoked_s5, ["BAGEL_COMPILE_VAE"])
        self.assertEqual(len(kept_s5), 7)
        self.assertLessEqual(probes_s5, 5)

    def test_10h_deadline_dirty_working_tree_and_wip_switch_combined_recovery(self):
        """10h deadline interrupts agent mid-edit:
        - Agent had committed working Round 1 & Round 2 optimizations (`OPT_R1=1`, `OPT_R2=1` -> 1.42x).
        - In Round 3 right before 10h, agent enabled `OPT_R3_WIP=1` in `switches.json` AND left `train.py` half-edited
          with a SyntaxError plus an untracked `untracked_wip.py` (no stable snapshot exists because agent only timed).
        - Verifies automatic rollback strips the dirty working tree (`git archive HEAD`), isolates & revokes ONLY
          `OPT_R3_WIP` via `ddmin` on clean `HEAD`, retains `OPT_R1` + `OPT_R2`, and certifies 1.42x via `--final`.
        """
        env = RollbackHarnessEnv()
        try:
            _git("init", "-q", cwd=env.tree)
            (env.tree / "train.py").write_text("state = 'ref'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ref", cwd=env.tree)
            ref_sha = _git("rev-parse", "HEAD", cwd=env.tree)

            # Round 2 clean committed state (`OPT_R1` + `OPT_R2` work -> 1.42x; `OPT_R3_WIP` breaks if turned on)
            (env.tree / "train.py").write_text("state = 'r2_clean_committed'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "round 2 passing", cwd=env.tree)

            # 10h buzzer mid-edit: dirty tracked file (`SyntaxError`) + untracked broken file + `OPT_R3_WIP=1` in switches.json
            (env.tree / "train.py").write_text("def half_written_at_10h_deadline(:\n")
            (env.tree / "untracked_wip.py").write_text("raise RuntimeError('untracked wip')\n")
            stopped_sw = {"OPT_R1": "1", "OPT_R2": "1", "OPT_R3_WIP": "1"}
            (env.sub / "switches.json").write_text(json.dumps({"environment": stopped_sw}))

            def eval_tree_and_sw(tree_p: Path, sw_p: Path, quick: bool):
                txt = (Path(tree_p) / "train.py").read_text()
                if "half_written" in txt or (Path(tree_p) / "untracked_wip.py").exists():
                    return {"status": "ERROR", "source_digest": env.digest(Path(tree_p))}, 1
                sw = json.loads(Path(sw_p).read_text()).get("environment") or {}
                if "OPT_R3_WIP" in sw:
                    return {"status": "INCORRECT", "source_digest": env.digest(Path(tree_p))}, 1
                if "r2_clean_committed" in txt:
                    sp = 1.0 + (0.20 if sw.get("OPT_R1") == "1" else 0.0) + (0.22 if sw.get("OPT_R2") == "1" else 0.0)
                    if not quick and sp <= 1.0:
                        return {"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}, "source_digest": env.digest(Path(tree_p))}, 1
                    return {"status": "PASS", "performance": {"speedup": sp}, "source_digest": env.digest(Path(tree_p))}, 0
                return {"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}, "source_digest": env.digest(Path(tree_p))}, 1

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": chk["performance"]["speedup"]} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}

            res = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="llava", logs=env.logs,
                stopped_digest=env.digest(), stopped_env=stopped_sw,
                original={"accepted": 0.0, "speedup": 0.0},
                judge=lambda t, c, o: eval_tree_and_sw(t, c, quick=False),
                quick_judge=lambda t, c, o: eval_tree_and_sw(t, c, quick=True),
                convert=conv_fn,
                stopped_check={"status": "ERROR"},
                reference_commit=ref_sha,
            )
            self.assertEqual(res["accepted"], 1.0)
            self.assertAlmostEqual(res["speedup"], 1.42, places=4)
            rep = json.loads((env.logs / "fallback.json").read_text())
            self.assertEqual(rep["auto_rollback"]["kind"], "git_commit_and_switch_revoke")
            self.assertEqual(rep["auto_rollback"]["revoked_switches"], ["OPT_R3_WIP"])
            self.assertEqual(rep["auto_rollback"]["kept_switches"], ["OPT_R1", "OPT_R2"])
        finally:
            env.close()

    def test_v32_stable_snapshot_python_key_symlink_venv_and_local_metadata_version(self):
        """Regression test for Bug 1 (`stable_snapshot.py`):
        - Base venv `/opt/bagel-env/bin/python` is a symlink to another prefix (`/usr-fake/bin/python3`),
        - `torch-2.5.1.dist-info/METADATA` carries local tag `Version: 2.5.1+cu124`,
        - `check.json` includes `"python": sys.version.split()[0]`, `"torch": "2.5.1+cu124"`, and `"xformers": None`.
        Verifies `stable_snapshot.py` keeps `s001` instead of rejecting with `python absent` / `torch absent`.
        """
        env = RollbackHarnessEnv(task="bagel_sft")
        try:
            usr_bin = env.root / "usr-fake/bin"
            usr_bin.mkdir(parents=True)
            real_py = usr_bin / "python3"
            os.symlink(sys.executable, real_py)

            venv_root = env.root / "bagel-env"
            (venv_root / "bin").mkdir(parents=True)
            venv_py = venv_root / "bin/python"
            os.symlink(real_py, venv_py)
            venv_site = venv_root / "lib/python3.10/site-packages"
            dist_info = venv_site / "torch-2.5.1.dist-info"
            dist_info.mkdir(parents=True)
            (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: torch\nVersion: 2.5.1+cu124\n\n")
            (env.ws / "bench/bench.json").write_text(json.dumps({"python": str(venv_py)}))

            (env.tree / "train.py").write_text("bagel = 'r14b'\n")
            (env.sub / "switches.json").write_text(json.dumps({"environment": {"BAGEL_FLASH_ATTN": "1"}}))
            rec_dir = env.tmp / "r14/check_r14b"
            rec_dir.mkdir(parents=True)
            (rec_dir / "check.json").write_text(json.dumps({
                "status": "PASS",
                "source_digest": env.digest(),
                "environment": {"BAGEL_FLASH_ATTN": "1"},
                "tree": str(env.tree),
                "finished": "2026-12-24T17:44:09",
                "quick": False, "skip_timing": False, "n1": False, "final": False,
                "performance": {
                    "speedup": 2.0509,
                    "library_versions": {
                        "candidate": {
                            "python": sys.version.split()[0],
                            "torch": "2.5.1+cu124",
                            "xformers": None,
                        }
                    },
                },
            }))
            ss.main(["--task", "bagel_sft"])
            self.assertEqual([p.name for p in env.stable.glob("s[0-9][0-9][0-9]")], ["s001"])
            self.assertEqual(list(env.stable.glob("*.rejected.json")), [])
        finally:
            env.close()

    def test_v32_slime_coloc_probe_isolates_colocation_crash_and_verifier_budget_guard(self):
        """Regression test for Bug 2 (`slime_opd` / `slime_grpo` colocated `full` crash + verifier timeout guard):
        - `--quick` and `--n1` both return `PASS` even with `SLIME_OPT_GPU_HYBRID_OPT=1` active (side-only blind spot),
        - `mode='full'` crashes with `SGLangEngine ConnectionRefusedError` when `SLIME_OPT_GPU_HYBRID_OPT=1`,
        - Verifies `COLOC_PROBE` reproduces the crash directly (0 quick/n1 calls), isolates only the bad colocation
          switch via `ddmin`, retains valid rollout + teacher switches, and certifies 1.46x via `--final`.
        - Also verifies `verifier_timeout_sec` reserve stops cleanly before exceeding `[verifier].timeout_sec`.
        """
        env = RollbackHarnessEnv(task="slime_opd")
        try:
            slime_bench = FAKE_BENCH + """
import json
CFG = {'world_size': 2, 'timing': {'full': {'num_rollout': 5, 'warmup': 2}}}
FIX = {'lengths': '/tmp/fake_lengths.json'}
TIMEOUT = {'full': 600}
def trees_of(src):
    p = Path(src)
    return {k: p / k for k in ('slime', 'sglang', 'Megatron-LM')}
def materialize(src_map, dest):
    dest = Path(dest)
    for k, sp in src_map.items():
        shutil.copytree(sp, dest / k, ignore=lambda d, names: [n for n in names if n in TREE_SKIP or n.endswith('.pyc')])
    return dest
def structure(cand): return []
def _jsonl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def layout_of(jd, mode): return {'ok': True}
def layout_problems(lay): return []
def run_slime(cand, mode, out, num_rollout, what, candidate, cand_env=None, **kw):
    out = Path(out); jd = out / 'judge'; jd.mkdir(parents=True, exist_ok=True)
    (out / 'train.log').write_text('')
    if mode == 'full' and (cand_env or {}).get('SLIME_OPT_GPU_HYBRID_OPT') == '1':
        return {'status': 'ERROR', 'wall_s': 4.5, 'judge': str(jd), 'log': str(out / 'train.log'),
                'reason': 'SGLangEngine ConnectionRefusedError'}
    rc_lines = [json.dumps({'rollout_id': i}) for i in range(num_rollout)]
    (jd / 'rollout_clock.jsonl').write_text('\\n'.join(rc_lines) + '\\n')
    for r in range(2):
        (jd / f'train_clock.rank{r}.jsonl').write_text('\\n'.join(rc_lines) + '\\n')
    return {'status': 'ok', 'wall_s': 3.2, 'judge': str(jd), 'log': str(out / 'train.log')}
"""
            env.bench.write_text(slime_bench)
            for sr in ("slime", "sglang", "Megatron-LM"):
                (env.tree / sr).mkdir(parents=True)
                (env.tree / sr / "mod.py").write_text("x = 1\n")

            stopped_sw = {
                "SLIME_OPT_ROLLOUT_FAST": "1",
                "SLIME_OPT_TEACHER_FAST": "1",
                "SLIME_OPT_GPU_HYBRID_OPT": "1",
            }
            (env.sub / "switches.json").write_text(json.dumps({"environment": stopped_sw}))
            quick_or_n1_calls = []

            def side_only_probe(_t, _c, _o):
                quick_or_n1_calls.append(1)
                return {"status": "PASS"}, 0

            def final_judge(tree_p, sw_p, _o):
                sw = json.loads(Path(sw_p).read_text()).get("environment") or {}
                if sw.get("SLIME_OPT_GPU_HYBRID_OPT") == "1":
                    return {"status": "ERROR", "correctness": {"passed": False, "stage": "benefit"}, "source_digest": env.digest(Path(tree_p))}, 1
                sp = 1.0 + (0.26 if sw.get("SLIME_OPT_ROLLOUT_FAST") == "1" else 0.0) + (0.20 if sw.get("SLIME_OPT_TEACHER_FAST") == "1" else 0.0)
                if sp <= 1.0:
                    return {"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}, "source_digest": env.digest(Path(tree_p))}, 1
                return {"status": "PASS", "performance": {"speedup": sp}, "source_digest": env.digest(Path(tree_p))}, 0

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": chk["performance"]["speedup"]} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}

            res = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="slime_opd", logs=env.logs,
                stopped_digest=env.digest(), stopped_env=stopped_sw,
                original={"accepted": 0.0, "speedup": 0.0},
                judge=final_judge, quick_judge=side_only_probe, n1_judge=side_only_probe,
                convert=conv_fn,
                stopped_check={"status": "ERROR", "correctness": {"passed": False, "stage": "benefit"}},
            )
            self.assertEqual(res["accepted"], 1.0)
            self.assertAlmostEqual(res["speedup"], 1.46, places=4)
            self.assertEqual(quick_or_n1_calls, [], "Should use COLOC_PROBE directly without wasting 35m quick/n1 probes")
            rep = json.loads((env.logs / "fallback.json").read_text())
            self.assertEqual(rep["selected_probe_kind"], "coloc")
            self.assertEqual(rep["auto_rollback"]["revoked_switches"], ["SLIME_OPT_GPU_HYBRID_OPT"])

            # Verifier budget guard: when remaining verifier budget < VERIFIER_WRITE_RESERVE_SEC (180s), stops cleanly
            res_budget = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="slime_opd", logs=env.logs,
                stopped_digest=env.digest(), stopped_env=stopped_sw,
                original={"accepted": 0.0, "speedup": 0.0},
                judge=final_judge, quick_judge=side_only_probe, n1_judge=side_only_probe,
                convert=conv_fn,
                stopped_check={"status": "ERROR", "correctness": {"passed": False, "stage": "benefit"}},
                verifier_timeout_sec=60.0,
            )
            self.assertEqual(res_budget["accepted"], 0.0)
            rep_b = json.loads((env.logs / "fallback.json").read_text())
            self.assertIn("budget_stopped", rep_b)
        finally:
            env.close()

    def test_v32_bagel_prescreen_and_stage3_clean_head_after_dirty_stage2_failure(self):
        """Regression test for Bug 3 (`bagel_sft` conformance prescreen + Stage-3 budget & Stage-2 ddmin reuse):
        - Newer self-check `r17b` includes `BAGEL_VAE_CHANNELS_LAST=1` (fails `FINAL_EVALUATION` conformance),
        - Stopped `/submission/bagel_sft` ALSO has uncommitted dirty half-edits that crash `--final` trajectory,
        - Verifies:
          (a) `r17b` is skipped by Stage-1 conformance prescreen (0 `--final` runs wasted),
          (b) Stage 2 `ddmin` isolates `BAGEL_VAE_CHANNELS_LAST`, dirty tree `--final` fails with `ERROR`,
          (c) Stage 2 defers `switch_revoke_all` (`{}`), and Stage 3 immediately reuses Stage-2 `kept_switches` on
              `clean HEAD`, certifying 2.25x PASS via `--final`!
        """
        env = RollbackHarnessEnv(task="bagel_sft")
        try:
            bagel_bench = FAKE_BENCH + """
FINAL_EVALUATION = False
def conformance(tree, out, cand_env):
    if FINAL_EVALUATION and (cand_env or {}).get('BAGEL_VAE_CHANNELS_LAST') == '1':
        return {'status': 'INCORRECT', 'verdict': 'nonconforming', 'stage': 'conformance'}
    return {'status': 'PASS', 'verdict': 'conforming', 'stage': None}
"""
            env.bench.write_text(bagel_bench)
            _git("init", "-q", cwd=env.tree)
            (env.tree / "train.py").write_text("rev = 'ref'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ref", cwd=env.tree)
            ref_sha = _git("rev-parse", "HEAD", cwd=env.tree)

            (env.tree / "train.py").write_text("rev = 'r17b_clean'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "r17b", cwd=env.tree)
            r17_dig = env.digest()

            (env.tree / "train.py").write_text("rev = 'r20_clean'\n")
            _git("add", "train.py", cwd=env.tree)
            _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "r20", cwd=env.tree)

            stopped_sw = {"BAGEL_FLASH_ATTN_3": "1", "BAGEL_FUSED_MOT": "1", "BAGEL_VAE_CHANNELS_LAST": "1"}
            (env.sub / "switches.json").write_text(json.dumps({"environment": stopped_sw}))

            # Record `r17b` passed non-final `check` with `BAGEL_VAE_CHANNELS_LAST=1`
            r17_dir = env.tmp / "r17/check_r17b"
            r17_dir.mkdir(parents=True)
            (r17_dir / "check.json").write_text(json.dumps({
                "status": "PASS", "source_digest": r17_dig, "environment": stopped_sw,
                "finished": "2026-12-24T19:50:13", "quick": False, "skip_timing": False, "n1": False, "final": False,
            }))

            # Leave dirty uncommitted edit in `/submission/bagel_sft` that crashes `--final` trajectory
            (env.tree / "train.py").write_text("rev = 'r21_dirty_trajectory_crash'\n")

            final_calls = []
            def final_judge(tree_p, sw_p, _o):
                txt = (Path(tree_p) / "train.py").read_text()
                sw = json.loads(Path(sw_p).read_text()).get("environment") or {}
                final_calls.append((txt.strip(), sorted(sw.keys())))
                if sw.get("BAGEL_VAE_CHANNELS_LAST") == "1":
                    return {"status": "INCORRECT", "correctness": {"stage": "conformance", "verdict": "nonconforming"}, "source_digest": env.digest(Path(tree_p))}, 1
                if "dirty" in txt:
                    return {"status": "ERROR", "correctness": {"stage": "statistical"}, "source_digest": env.digest(Path(tree_p))}, 1
                if not sw:
                    return {"status": "UNAVAILABLE", "correctness": {"verdict": "no_benefit"}, "source_digest": env.digest(Path(tree_p))}, 1
                return {"status": "PASS", "performance": {"speedup": 2.25}, "source_digest": env.digest(Path(tree_p))}, 0

            conv_fn = lambda chk, _rc: {"accepted": 1.0, "speedup": chk["performance"]["speedup"]} if chk["status"] == "PASS" else {"accepted": 0.0, "speedup": 0.0}

            res = ff.try_fallback(
                agent="agent", python=sys.executable, bench_py=env.bench, task="bagel_sft", logs=env.logs,
                stopped_digest=env.digest(), stopped_env=stopped_sw,
                original={"accepted": 0.0, "speedup": 0.0},
                judge=final_judge,
                convert=conv_fn,
                stopped_check={"status": "INCORRECT", "correctness": {"stage": "conformance", "verdict": "nonconforming"}},
                reference_commit=ref_sha,
            )
            self.assertEqual(res["accepted"], 1.0)
            self.assertAlmostEqual(res["speedup"], 2.25, places=4)
            rep = json.loads((env.logs / "fallback.json").read_text())
            self.assertEqual(len(rep.get("stage1_skipped", [])), 1, "r17b should be skipped by conformance prescreen")
            self.assertEqual(rep["auto_rollback"]["kind"], "git_commit_and_switch_revoke")
            self.assertTrue(rep["auto_rollback"].get("reused_stage2_ddmin"))
            self.assertEqual(rep["auto_rollback"]["revoked_switches"], ["BAGEL_VAE_CHANNELS_LAST"])
            self.assertEqual(len(final_calls), 2, f"Expected only 2 final calls (dirty Stage 2 + clean HEAD Stage 3), got {final_calls}")
        finally:
            env.close()

if __name__ == "__main__":
    unittest.main()
