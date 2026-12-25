"""Unit tests for the open-source RBA harness (`agents/`) and `oversub-v2` (`infra/oversub/`, `infra/slotd/`)."""
import http.client
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import claude_goal, dsh_cli, rba_harness  # noqa: E402


class TestRBAHarness(unittest.TestCase):
    def test_all_eight_public_tasks_render_addendum_and_skills(self):
        public_tasks = [
            "llava", "yoco", "nanochat", "bagel_sft",
            "r3", "gaussian_splatting", "gaussian-splatting",
            "slime_grpo", "slime_opd",
        ]
        for task in public_tasks:
            add = rba_harness.render_addendum(task, full_budget=True)
            self.assertIn("## How to work: rounds", add)
            self.assertIn("Keep the submission passing.", add)
            self.assertIn("Use all of your working time.", add)
            self.assertIn("/submission/WORK_LOG.md", add)
            if task in ("nanochat", "r3"):
                self.assertIn("Use the judge's commands as the task statement gives them", add)
            else:
                self.assertNotIn("Use the judge's commands as the task statement gives them", add,
                                 f"Task {task} fell back to generic command block!")
            for skill_name, _ in rba_harness.SKILLS:
                self.assertTrue((rba_harness.SKILLS_SOURCE / skill_name / "SKILL.md").is_file(),
                                f"Missing skill card {skill_name}")
                self.assertIn(f"/opt/researchboost/skills/{skill_name}/SKILL.md", add)

    def test_continuation_and_goal_prompts_hide_remaining_time(self):
        cont = rba_harness.continuation_message(full_budget=True)
        self.assertIn("WORK_LOG.md", cont)
        self.assertIn("does not end early", cont)
        goal_cmd = claude_goal.goal_command(20.0, full_budget=True)
        self.assertTrue(goal_cmd.startswith("/goal "))
        self.assertLessEqual(len(goal_cmd) - len("/goal "), claude_goal.GOAL_MAX_CHARS)

    def test_pause_interval_union_and_monotonic_guard(self):
        rec = rba_harness.HarnessRecord(
            mode="rba",
            task="llava",
            deadline=10000,
            timeout_sec=36000.0,
            timeout_source="test",
            threshold_sec=1200.0,
            max_continuations=500,
            api_pause_max_sec=3600.0,
            gpu_wait_pause_max_sec=14400.0,
        )
        # Overlapping 100s API pause [100, 300] (200s) and GPU wait [200, 500] (300s) -> union is [100, 500] = 400s (NOT 500s!)
        t1 = rba_harness.Turn(index=1, prompt_kind="instruction", started=100.0, ended=300.0, api_error=True, api_pause_sec=200.0)
        rec.turns.append(t1)
        rec.api_pause_intervals = [[100.0, 300.0]]
        rec.gpu_wait_intervals = [[200.0, 500.0]]
        self.assertAlmostEqual(rec.counted_pause_sec(), 400.0, places=3)
        # Monotonic guard: even if intervals shrink, pause never rolls backward
        rec.gpu_wait_intervals = [[200.0, 250.0]]
        self.assertAlmostEqual(rec.counted_pause_sec(), 400.0, places=3)

    def test_dsh_cli_patch_and_install_script(self):
        scr = dsh_cli.install_script()
        self.assertIn("https://nodejs.org/dist", scr)
        patch = dsh_cli.build_patch("deepseek-flash", "/logs/agent/sessions", reasoning_effort="max", compaction_threshold_ratio=0.256)
        self.assertEqual(patch[0]["config"]["reasoningEffort"], "max")


class TestOversubV2Broker(unittest.TestCase):
    def test_broker_k8s_owner_route_and_unquarantine(self):
        with tempfile.TemporaryDirectory(prefix="ov2-test-") as td:
            td_p = Path(td)
            sock_p = td_p / "broker.sock"
            proc = subprocess.Popen(
                [
                    sys.executable, "-u", str(ROOT / "infra/oversub/lease_broker_v2.py"),
                    "--socket", str(sock_p),
                    "--gpus", "4,5",
                    "--state-dir", str(td_p / "state"),
                    "--dry-run",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    if sock_p.exists():
                        break
                    time.sleep(0.1)
                self.assertTrue(sock_p.exists(), "Broker socket did not appear")

                def req(method: str, path: str, body: dict | None = None):
                    conn = http.client.HTTPConnection("localhost", timeout=5.0)
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(5.0)
                    s.connect(str(sock_p))
                    conn.sock = s
                    try:
                        payload = json.dumps(body).encode() if body is not None else None
                        hdrs = {"Content-Type": "application/json"} if payload else {}
                        conn.request(method, path, body=payload, headers=hdrs)
                        r = conn.getresponse()
                        return r.status, json.loads(r.read().decode())
                    finally:
                        conn.close()

                code, health = req("GET", "/v1/health")
                self.assertEqual(code, 200)
                self.assertTrue(health.get("ok"))

                # K8s cgroup owner containing slashes must return 200, not 404
                from urllib.parse import quote
                k8s_owner = "/kubepods.slice/pod123/trial-a"
                code, st = req("GET", f"/v1/owner/{quote(k8s_owner, safe='')}/state")
                self.assertEqual(code, 200)
                self.assertIn("credited_wait_s", st)

                # Unquarantine endpoint
                code, uq = req("POST", "/v1/unquarantine", {})
                self.assertEqual(code, 200)
                self.assertTrue(uq.get("ok"))

                # CLI bridge checks: oversub_run.generate_profiles + gpu_claim.py status & run
                spec_ov = importlib.util.spec_from_file_location("oversub_run_mod", ROOT / "infra/oversub/oversub_run.py")
                ov_mod = importlib.util.module_from_spec(spec_ov)
                spec_ov.loader.exec_module(ov_mod)
                profs = ov_mod.generate_profiles(td_p / "profiles", 0, {1, 2}, dry_run=True)
                self.assertEqual(json.loads(profs[2].read_text())["logical_gpu_count"], 2)

                r_st = subprocess.run(
                    [sys.executable, str(ROOT / "infra/oversub/gpu_claim.py"), "status", "--socket", str(sock_p)],
                    capture_output=True, text=True, check=True,
                )
                self.assertIn('"free_gpus"', r_st.stdout)

                r_run = subprocess.run(
                    [
                        sys.executable, str(ROOT / "infra/oversub/gpu_claim.py"),
                        "run", "--socket", str(sock_p), "--gpus", "1", "--kind", "eval",
                        "--", sys.executable, "-c", "import os; assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('4', '5'), os.environ.get('CUDA_VISIBLE_DEVICES')",
                    ],
                    capture_output=True, text=True, check=True,
                )
                self.assertEqual(r_run.returncode, 0)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()


class TestSlotdOversubSpec(unittest.TestCase):
    def test_co_location_requires_the_same_declared_broker(self):
        from infra.slotd import slotd
        daemon = slotd.Daemon.__new__(slotd.Daemon)
        daemon.cfg, daemon.foreign = {}, {}
        slot = slotd.Slot("g0-3", [0, 1, 2, 3], [], [], True)
        spec = dict(slot_mode="OVERSUB", gpus=4, cmd=["oversub_run.py", "--broker-socket", "/run/a.sock"])
        wrapper = dict(slot_mode="OVERSUB", gpus=4, cmd=["bash", "launch.sh"])

        def problem(first, second):
            row = dict(id=1, slot=slot.name, spec=json.dumps(first))
            return daemon.slot_problem(slot, {i: [row] for i in slot.gpus}, set(), set(), 0, 0, spec=second)

        self.assertIsNone(problem(spec, spec))
        self.assertIsNone(problem(spec, dict(wrapper, env={"RBB_HOST_LEASE_SOCK": "/run/a.sock"})))
        for other in (wrapper, dict(wrapper, cmd=["oversub_run.py", "--broker-socket=/run/b.sock"]),
                      dict(wrapper, cmd=["oversub_run.py", "--broker-socket", "relative.sock"]),
                      dict(spec, env={"RBB_HOST_LEASE_SOCK": "/run/b.sock"})):
            self.assertIn("broker socket", problem(spec, other))
            self.assertIn("broker socket", problem(other, spec))
        self.assertIn("broker socket", problem(wrapper, wrapper))

    def test_slotd_oversub_helpers(self):
        spec = importlib.util.spec_from_file_location("slotd_mod", ROOT / "infra/slotd/slotd.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.job_slot_mode({"slot_mode": "OVERSUB", "gpus": 4}), "OVERSUB")
        self.assertEqual(mod.job_slot_mode({"gpus": 4}), "EXCLUSIVE")
        self.assertEqual(mod.job_oversub_gpus({"slot_mode": "OVERSUB", "gpus": 4}), 4)
        self.assertEqual(mod.job_oversub_max({"slot_mode": "OVERSUB", "gpus": 4}), 2)
        for bad_flag in ("--label", "-l", "--label-file"):
            self.assertIn(bad_flag, mod.FORBIDDEN_DOCKER)

    def test_all_task_compose_files_enable_init_and_final_fallback_synced(self):
        ref_fb = (ROOT / "tasks/gaussian_splatting/tests/final_fallback.py").read_bytes()
        for task_dir in sorted((ROOT / "tasks").iterdir()):
            if not task_dir.is_dir():
                continue
            compose_txt = (task_dir / "environment/docker-compose.yaml").read_text()
            self.assertIn("init: true", compose_txt, f"{task_dir.name} missing init: true")
            self.assertEqual((task_dir / "tests/final_fallback.py").read_bytes(), ref_fb,
                             f"{task_dir.name} final_fallback.py out of sync")
            self.assertTrue(bool((task_dir / "tests/test.sh").stat().st_mode & 0o111),
                            f"{task_dir.name}/tests/test.sh is not executable")

    def test_run_trials_slotd_cpus_and_shimmed_cvd_and_quota_exception(self):
        import os
        from unittest.mock import patch
        from scripts import run_trials
        from agents import rba_harness
        from harbor.agents.installed.base import NonZeroAgentExitCodeError

        self.assertTrue(issubclass(rba_harness.ApiQuotaSuspended, NonZeroAgentExitCodeError))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            compose = td_p / "compose.slot.yaml"
            compose.write_text("services:\n  main:\n    cpuset: \"2-47,98-143\"\n")
            with patch.dict(os.environ, {"SLOTD_GPUS": "0,1", "SLOTD_CPUS": "2-24,98-120",
                                         "SLOTD_SLOT_MODE": "EXCLUSIVE", "SLOTD_COMPOSE": str(compose)}):
                args = run_trials.parse_args(["--env-file", str(ROOT / "researchboost.env.example"),
                                              "--jobs-dir", str(td_p / "jobs"), "--dry-run", "--trial", "llava:nop"])
                self.assertEqual(args.gpu_ids, ["0", "1"])

    def test_slime_verify_candidate_error_on_frozen_benefit_and_llava_reserved(self):
        spec_g = importlib.util.spec_from_file_location("slime_grpo_verify", ROOT / "tasks/slime_grpo/tests/verify.py")
        vg = importlib.util.module_from_spec(spec_g)
        spec_g.loader.exec_module(vg)
        frozen_crash = {
            "status": "ERROR",
            "correctness": {"stage": "benefit"},
            "performance": {"reference_source": "frozen", "runs": {"cand": {"status": "ERROR"}}},
        }
        self.assertTrue(vg.candidate_error(frozen_crash))
        self.assertFalse(vg.measure_again(frozen_crash))

        spec_l = importlib.util.spec_from_file_location("llava_verify", ROOT / "tasks/llava/tests/verify.py")
        vl = importlib.util.module_from_spec(spec_l)
        spec_l.loader.exec_module(vl)
        self.assertIn("CUDA_VISIBLE_DEVICES", vl.LLAVA_RESERVED)
        self.assertIn("TRITON_CACHE_DIR", vl.LLAVA_RESERVED)
        self.assertTrue(vl.candidate_error({"status": "ERROR", "correctness": {"stage": "bitwise"}}))
        self.assertTrue(vl.candidate_error({"status": "ERROR", "correctness": {"stage": "statistical", "verdict": "error"}}))

    def test_round2_multirepo_snapshot_git_preservation_and_gateway_owner(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts import auto_rollback
        from infra.oversub import gateway_span_reporter as gsr

        # 1. Snapshot apply preserves nested .git directories across all 3 Slime sub-repos
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dst = root / "slime_grpo"
            snap_tree = root / "s001" / "tree"
            for sr in ("slime", "sglang", "Megatron-LM"):
                (dst / sr / ".git").mkdir(parents=True)
                (dst / sr / ".git" / "HEAD").write_text(f"ref: refs/heads/{sr}\n")
                (dst / sr / "old_dirty.py").write_text("bad = 1\n")
                (snap_tree / sr).mkdir(parents=True)
                (snap_tree / sr / "clean.py").write_text("good = 1\n")
            auto_rollback._replace_tree_preserving_git(snap_tree, dst)
            for sr in ("slime", "sglang", "Megatron-LM"):
                self.assertEqual((dst / sr / ".git" / "HEAD").read_text(), f"ref: refs/heads/{sr}\n")
                self.assertFalse((dst / sr / "old_dirty.py").exists())
                self.assertEqual((dst / sr / "clean.py").read_text(), "good = 1\n")

        # 2. Multi-step multi-repo revision map parsing
        revs = auto_rollback._parse_multi_repo_revs(
            "sub-repos rolled back to Megatron-LM=aaa111,sglang=bbb222,slime=ccc333"
        )
        self.assertEqual(revs, {"Megatron-LM": "aaa111", "sglang": "bbb222", "slime": "ccc333"})
        clean_revs = auto_rollback._parse_multi_repo_revs(
            "clean HEAD across sub-repos (Megatron-LM=111,sglang=222,slime=333)"
        )
        self.assertEqual(clean_revs, {"Megatron-LM": "111", "sglang": "222", "slime": "333"})

        # 3. Gateway SpanTracker resolves GPU_CLAIM_OWNER even when listed after other env vars
        tracker = gsr.SpanTracker(state_file=None, broker_sock=None)
        fake_inspect = json.dumps([
            {
                "Id": "abc123def4567890",
                "NetworkSettings": {"Networks": {"proj_default": {"IPAddress": "172.28.0.5"}}},
                "Config": {"Env": ["PATH=/usr/bin:/bin", "HOME=/root", "GPU_CLAIM_OWNER=ov2-worker-5"]},
            }
        ])
        with patch.object(
            gsr.subprocess,
            "run",
            side_effect=[
                SimpleNamespace(returncode=0, stdout="abc123def456\n", stderr=""),
                SimpleNamespace(returncode=0, stdout=fake_inspect, stderr=""),
            ],
        ):
            self.assertEqual(tracker.resolve_owner("172.28.0.5"), "ov2-worker-5")

    def test_claude_and_antigravity_auth_env_and_same_mtime_snapshot_copy(self):
        import os
        from unittest.mock import patch
        from agents.claude_code_rba import ClaudeCodeRBA
        from agents.antigravity_rba import AntigravityRBA
        from scripts import stable_snapshot

        with tempfile.TemporaryDirectory() as td:
            logs_d = Path(td) / "logs"
            logs_d.mkdir()
            with patch.dict(
                os.environ,
                {"ANTHROPIC_AUTH_TOKEN": "tok-bearer-test", "ANTHROPIC_BASE_URL": "https://gw.example/v1"},
                clear=False,
            ):
                os.environ.pop("ANTHROPIC_API_KEY", None)
                cc = ClaudeCodeRBA(logs_dir=logs_d, model_name="anthropic/claude-sonnet-4-6")
                cc_env = cc._resolve_auth_env()
                self.assertEqual(cc_env.get("ANTHROPIC_AUTH_TOKEN"), "tok-bearer-test")
                self.assertNotIn("ANTHROPIC_API_KEY", cc_env)
                self.assertEqual(cc_env.get("ANTHROPIC_BASE_URL"), "https://gw.example/v1")

            with patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "gem-test-key", "GOOGLE_GEMINI_BASE_URL": "https://gem.example/v1"},
                clear=False,
            ):
                agy = AntigravityRBA(logs_dir=logs_d, model_name="gemini/gemini-4-neon")
                agy_env = agy._run_env()
                self.assertEqual(agy_env.get("GEMINI_API_KEY"), "gem-test-key")
                self.assertEqual(agy_env.get("GOOGLE_GEMINI_BASE_URL"), "https://gem.example/v1")

            # Same-mtime, same-size mutation must copy new bytes rather than hard-linking stale bytes
            src = Path(td) / "src_env"
            s1 = Path(td) / "s001_env"
            s2 = Path(td) / "s002_env"
            src.mkdir()
            mod_f = src / "mod.py"
            mod_f.write_text("a = 1\n")
            orig_st = mod_f.stat()
            stable_snapshot.copy_env(src, s1, None)
            mod_f.write_text("a = 2\n")
            os.utime(mod_f, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            stable_snapshot.copy_env(src, s2, s1)
            self.assertEqual((s2 / "mod.py").read_text(), "a = 2\n")
            self.assertEqual((s1 / "mod.py").read_text(), "a = 1\n")

            # Verify ClaudeCodeRBA installs `$CLAUDE_CONFIG_DIR/CLAUDE.md` under `harness=rba` even when `goal=False`
            import inspect
            run_src = inspect.getsource(ClaudeCodeRBA.run)
            self.assertIn('if self._rba_mode() == "rba":\n            # Always persist', run_src)
            self.assertIn("await self._install_task_memory(environment, prompt)", run_src)


if __name__ == "__main__":
    unittest.main()
