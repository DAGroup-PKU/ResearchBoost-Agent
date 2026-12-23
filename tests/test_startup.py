"""CPU-only regression coverage. Use the same Harbor installation as the runner."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents import rba_harness as rh
from infra.oversub import oversub_run as pool
from infra.oversub.lease_broker_v2 import DualProtocolUnixServer, LeaseBrokerV2
from scripts import run_trials


class TestStartup(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        env = patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"})
        env.start()
        self.addCleanup(env.stop)
        for var in ("GPU_LEASE_SOCK", "RBB_HOST_LEASE_SOCK", "GPU_CLAIM_OWNER", "SLOTD_GPUS",
                    "OPENAI_BASE_URL", "OPENAI_API_BASE", "CODEX_AUTH_JSON_PATH"):
            os.environ.pop(var, None)

    def test_codex_runs_through_harbor_and_installs_skills(self):
        from agents.codex_npm import CodexNpm
        from harbor.models.agent.context import AgentContext
        from harbor.models.task.task import strip_canary
        os.environ["OPENAI_API_KEY"] = "offline-test-only"
        os.environ["OPENAI_BASE_URL"] = "https://example.invalid/v1"
        env = SimpleNamespace(default_user="agent", task_env_config=SimpleNamespace(workdir="/submission/llava"),
                              upload_dir=AsyncMock(), upload_file=AsyncMock(),
                              exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="", stderr="")))
        agent = CodexNpm(logs_dir=self.root, model_name="openai/step-5", harness="rba",
                         config=str(ROOT / "agents/configs/codex-1m.toml"), agent_timeout_sec=36000, max_continuations=1)
        (self.root / "sessions").mkdir()
        effective = agent._build_effective_config(os.environ["OPENAI_BASE_URL"])
        self.assertEqual(effective["model_auto_compact_token_limit"], 950000)
        self.assertEqual(effective["model_providers"][effective["model_provider"]]["base_url"],
                         os.environ["OPENAI_BASE_URL"])
        text = strip_canary((ROOT / "tasks/llava/instruction.md").read_text())
        asyncio.run(agent.run(text, env, AgentContext()))
        env.upload_dir.assert_any_await(rh.SKILLS_SOURCE, rh.SKILLS_TARGET)
        commands = [c.kwargs["command"] for c in env.exec.await_args_list]
        launch = next(c for c in commands if "codex exec " in c)
        self.assertIn("## How to work: rounds", launch)
        for name, _ in rh.SKILLS:
            self.assertIn(name + "/SKILL.md", launch)
            self.assertTrue(any("test -s " + rh.SKILLS_TARGET + "/" + name + "/SKILL.md" in c for c in commands))
        self.assertNotIn(os.environ["OPENAI_API_KEY"], str(env.exec.await_args_list))
        h = json.loads((self.root / "rba/harness.json").read_text())
        self.assertEqual((h["task"], h["turns"], h["notes"]), ("llava", 2, []))
        self.assertEqual(h["continuations"], 1)
        self.assertTrue(any("codex exec resume" in c and "--last" in c for c in commands))

    def test_codex_deadline_recovers_tool_counts_from_disk(self):
        from agents.codex_npm import CodexNpm
        from harbor.models.agent.context import AgentContext

        # The CLI stream can land after the harness cancels a turn at the deadline.
        agent = CodexNpm(logs_dir=self.root, model_name="openai/test", agent_timeout_sec=120)
        agent._rba_record = rh.HarnessRecord(
            mode="rba", task="gaussian-splatting", deadline=120, timeout_sec=120,
            timeout_source="trial", threshold_sec=1200, max_continuations=500,
            turns=[rh.Turn(index=1, prompt_kind="instruction", started=0, ended=120)],
            stop_reason="work deadline")
        (self.root / "codex.txt").write_text(
            '{"type":"thread.started","thread_id":"session"}\n'
            '{"type":"item.completed","item":{"type":"command_execution"}}\n')
        context = AgentContext()
        agent.populate_context_post_run(context)
        saved = json.loads((self.root / "rba/harness.json").read_text())
        self.assertEqual(saved["tool_calls"], 1)
        self.assertEqual(saved["turn_log"][0]["session_id"], "session")
        self.assertEqual(saved["stop_reason"], "work deadline")
        self.assertEqual(context.metadata["researchboost_harness"]["tool_calls"], 1)

    def test_missing_skills_abort_before_model_call(self):
        from agents.codex_npm import CodexNpm
        a = CodexNpm(logs_dir=self.root, model_name="openai/test", agent_timeout_sec=600)
        a.exec_as_root = AsyncMock()
        env = SimpleNamespace(upload_dir=AsyncMock(side_effect=OSError("offline")))
        with self.assertRaisesRegex(RuntimeError, "skill cards"):
            asyncio.run(a._rba_start(env, "task"))
        self.assertEqual(a._rba_record.stop_reason, "skill installation failed")

    def test_adapter_registry_and_endpoint_settings(self):
        from harbor.agents.factory import AgentFactory
        for entry in run_trials.HARNESS_AGENTS:
            with self.subTest(entry=entry):
                opts = dict(submission=".", sessions=".", used_min=1, total_budget_min=600) if "resume" in entry else {}
                agent = AgentFactory.create_agent_from_import_path(
                    entry, logs_dir=self.root, model_name="openai/test", harness="rba", agent_timeout_sec=36000, **opts)
                self.assertEqual(agent.options.harness, "rba")
                if "codex" in entry:
                    self.assertNotIn("model_provider", agent._build_effective_config("https://api.openai.com/v1"))
                    config = agent._build_effective_config("https://example.invalid/v1")
                    self.assertEqual(config["model_auto_compact_token_limit"], 256000)

    def test_real_drive_clips_preparation_and_unions_overlapping_waits(self):
        rec = rh.HarnessRecord("rba", "llava", 10000, 36000, "test", 1200, 500, api_pause_max_sec=3600)
        now = 100

        async def turn(prompt, resume):
            nonlocal now
            now = 300
            return rh.TurnOutcome(tool_calls=0, final_text="API Error: 503")

        state = dict(C_intervals=[[0, 90], [200, 300]], credited_wait_s=190,
                     uncredited_wait_s=0, infra_void=False)
        with patch.object(rh, "query_oversub_owner_state", return_value=state):
            asyncio.run(rh.drive(turn, first_prompt="task", record=rec, policy=None,
                                 budget="10h", clock=lambda: now))
            state["C_intervals"][-1][1] = 500
            self.assertEqual(rec.counted_pause_sec(), 400)
            self.assertEqual(rec.to_json()["gpu_wait_counted_sec"], 300)
            self.assertEqual(rec.api_pause_intervals, [(100, 300)])

    def test_missing_result_fails_even_when_child_returns_zero(self):
        for program in ("/usr/bin/false", "/usr/bin/true"):
            proc = subprocess.run([sys.executable, str(ROOT / "scripts/run_trials.py"),
                                   "--env-file", str(ROOT / "researchboost.env.example"),
                                   "--jobs-dir", str(self.root), "--smoke", "--trial", "llava:nop",
                                   "--harbor", program], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("NoTrialResult", proc.stdout)

    def test_external_pool_isolates_launchers_and_uses_physical_override_only_once(self):
        env = self.root / "input.env"
        env.write_text(f"RESEARCHBOOST_SCRATCH_ROOT={self.root}\n")
        os.environ.update(SLOTD_GPUS="0,1,2,3", SLOTD_SLOT_MODE="OVERSUB")
        owners, scratch = set(), set()
        for i in range(2):
            work = self.root / str(i)
            argv = ["pool", "--tasks", "llava", "--workers", "1", "--broker-socket", "offline.sock",
                    "--env-file", str(env), "--work-dir", str(work), "-a", "agents.codex_npm:CodexNpm",
                    "-m", "openai/test"]
            with patch.object(sys, "argv", argv), patch.object(pool, "wait_broker_ready"), \
                    patch.object(pool, "ensure_shims_built"), patch.object(pool, "generate_profiles",
                    return_value={2: Path("profile")}), patch.object(pool.subprocess, "call", return_value=0) as call:
                pool.main()
            child = call.call_args.kwargs["env"]
            self.assertNotIn("SLOTD_GPUS", child)
            owners.add(child["GPU_CLAIM_OWNER"])
            cmd = call.call_args.args[0]
            scratch.add(pool.load_env_file(Path(cmd[cmd.index("--env-file") + 1]))["RESEARCHBOOST_SCRATCH_ROOT"])
            with patch.dict(os.environ, child, clear=True):
                args = run_trials.parse_args(cmd[2:])
                harbor = run_trials.harbor_command(args, args.trials[0], "test")
                self.assertEqual(harbor.count("--extra-docker-compose"), 1)
                self.assertIn("--disable-verification", harbor)
                self.assertIn("agent_timeout_sec=36000", harbor)
        self.assertEqual((len(owners), len(scratch)), (2, 2))

    def test_completion_requires_actual_harness_and_exploration_artifacts(self):
        trial = dict(task="llava", agent="agents.codex_npm:CodexNpm")
        args = SimpleNamespace(harness="rba", harbor_args=[])
        result = dict(exception=None, trial_dir=self.root, rewards={"accepted": 0.0})
        check = lambda: run_trials.completion_error(args, trial, result)
        self.assertEqual(check(), "MissingRBAHarness")
        p = self.root / "agent/rba/harness.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(dict(harness="rba", turns=1)))
        self.assertIsNone(check())
        result["rewards"] = None
        self.assertEqual(check(), "MissingVerifierRewards")
        args.harbor_args.append("--disable-verification")
        os.environ["RBB_HOST_LEASE_SOCK"] = "test.sock"
        self.assertEqual(check(), "MissingReplayArtifacts")
        for item in ("submission/llava", "opt/candidate-env/bin"):
            (self.root / "artifacts" / item).mkdir(parents=True)
        (self.root / "artifacts/submission/switches.json").write_text("{}")
        self.assertEqual(check(), "MissingReplayArtifacts")
        (self.root / "artifacts/submission/llava/.git").mkdir()
        self.assertIsNone(check())
        trial["task"] = "gaussian_splatting"
        (self.root / "artifacts/submission/gaussian-splatting/.git").mkdir(parents=True)
        self.assertIsNone(check())
        trial["task"] = "slime_grpo"
        (self.root / "artifacts/submission/slime_grpo/slime/.git").mkdir(parents=True)
        self.assertEqual(check(), "MissingReplayArtifacts")
        for sub in ("sglang", "Megatron-LM"):
            (self.root / f"artifacts/submission/slime_grpo/{sub}/.git").mkdir(parents=True)
        self.assertIsNone(check())

    def test_explicit_missing_socket_fails_closed(self):
        from infra.oversub.sdk.svc_gpu_acquire import svc_gpu_acquire
        with self.assertRaises(FileNotFoundError):
            with svc_gpu_acquire(sock_path=str(self.root / "missing.sock")):
                self.fail("ran without a lease")

    def test_exclusive_slot_preserves_placement_and_rejects_misrouting(self):
        path = self.root / "compose.slot.yaml"
        os.environ.update(SLOTD_GPUS="4,5", SLOTD_SLOT_MODE="EXCLUSIVE", SLOTD_COMPOSE=str(path))
        cmd = ["--env-file", str(ROOT / "researchboost.env.example"), "--trial", "llava:nop"]
        args = run_trials.parse_args(cmd)
        self.assertEqual(args.extra_docker_compose, [path.resolve()])
        with self.assertRaises(SystemExit):
            run_trials.parse_args(cmd + ["--gpu-ids", "0,1"])
        os.environ["SLOTD_SLOT_MODE"] = "OVERSUB"
        with self.assertRaises(SystemExit):
            run_trials.parse_args(cmd)

    def test_slime_replay_checks_each_repository_and_restores_environment(self):
        from agents.replay import Replay
        from harbor.models.agent.context import AgentContext
        sub = self.root / "submission"
        repos = ("slime", "sglang", "Megatron-LM")
        for repo in repos:
            (sub / "slime_opd" / repo / ".git").mkdir(parents=True)
        (sub / "switches.json").write_text("{}")
        (self.root / "opt/candidate-env/bin").mkdir(parents=True)
        env = SimpleNamespace(task_env_config=SimpleNamespace(workdir="/submission/slime_opd"),
                              upload_dir=AsyncMock(), upload_file=AsyncMock(),
                              exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="/var/tmp/stage")))
        agent = Replay(logs_dir=self.root, submission=str(sub))
        ctx = AgentContext()
        asyncio.run(agent.run("", env, ctx))
        for repo in repos:
            self.assertIn("slime_opd/" + repo + " log", env.exec.await_args.args[0])
        self.assertEqual(ctx.metadata["replay"]["candidate_env"], str(self.root / "opt/candidate-env"))
        (sub / "slime_opd/sglang/.git").rmdir()
        with self.assertRaises(ValueError):
            asyncio.run(agent.run("", env, ctx))

    def test_next_process_cannot_join_draining_lease(self):
        broker = LeaseBrokerV2(host_gpus=[1], state_dir=self.root, dry_run=True, settle_scale=0)
        self.addCleanup(broker.close)
        request = {"owner": "same-trial", "gpus": 1}
        _, first = broker.acquire_http(request)
        self.assertEqual(first["status"], "GRANTED")
        with broker.lock:
            lease = broker.active_leases[first["lease_id"]]
            broker._begin_drain_locked(lease)
            self.assertIsNone(broker.owner_state(lease["owner"])["active_lease"])
            self.assertEqual(broker.gpu_owner[0], lease["lease_id"])
        _, second = broker.acquire_http(request)
        self.assertEqual(second["status"], "QUEUED")
        broker._finish_release(lease, "session_epollhup", 0)
        _, granted = broker.poll_ticket(second["ticket_id"])
        self.assertEqual(granted["status"], "GRANTED")
        self.assertNotEqual(granted["lease_id"], first["lease_id"])
        self.assertEqual(granted["lease_epoch"], first["lease_epoch"] + 1)

    def test_missing_telemetry_does_not_clear_quarantine(self):
        b = LeaseBrokerV2(host_gpus=[4], state_dir=self.root, dry_run=True)
        self.addCleanup(b.close)
        b.last_hw = {}
        self.assertIsNone(b._choose_gpus_locked(1, None, "gpu", set()))
        b.quarantined[0] = {"reason": "drain"}
        with patch.object(b, "_apps_query_fn", return_value=None):
            self.assertEqual(b.unquarantine()[0], 503)
        b._check_auto_unquarantine_locked({}, [], 0)
        b._check_auto_unquarantine_locked({}, [], 30)
        self.assertIn(0, b.quarantined)
        for t in (31, 37):
            b._check_auto_unquarantine_locked({4: {"mem_used_mib": 0}}, [], t)
        self.assertNotIn(0, b.quarantined)

    def test_duplicate_broker_cannot_unlink_socket(self):
        sock = self.root / "test.sock"
        srv = DualProtocolUnixServer(sock, None)
        self.addCleanup(srv.shutdown)
        with self.assertRaises(BlockingIOError):
            DualProtocolUnixServer(sock, None)
        self.assertTrue(sock.is_socket())
