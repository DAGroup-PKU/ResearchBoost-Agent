"""Run the RBA loop against a local protocol double; no model or network required."""
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from functools import partial
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from blind_claude import MODEL, propose
from blind_loop import Observation, optimize, verify_transfer


class BlindClaudeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.relay = self.root / "relay"
        self.relay.write_text(f"#!{sys.executable}\nprint('ANTHROPIC_MODEL={MODEL}')\n")
        self.relay.chmod(0o700)
        self.cli = self.root / "cli"
        self.call = partial(propose, relay=str(self.relay), claude=str(self.cli))

    def install_double(self, model):
        self.cli.write_text(f"""#!{sys.executable}
import os, sys, json
from pathlib import Path
args=sys.argv[1:]
assert args[args.index('--tools')+1] == ''
assert '--bare' in args and '--strict-mcp-config' in args and '--disable-slash-commands' in args
assert args[args.index('--model')+1] == {MODEL!r}
assert Path.home().resolve() == Path.cwd().resolve()
assert 'PARENT_CANARY' not in os.environ
msg=json.load(sys.stdin)
assert 'HOLDOUT_CANARY' not in json.dumps(msg)
assert 'PRIVATE_SCORER_KEY' not in json.dumps(msg)
print(json.dumps(dict(modelUsage=dict.fromkeys([{model!r}], dict()), result=json.dumps(dict(hypothesis='trial',source='revision')))))
""")
        self.cli.chmod(0o700)

    def test_loop(self):
        self.install_double(MODEL)
        hidden = []
        def holdout(source):
            hidden.append(source)
            return Observation(True, 1, {"HOLDOUT_CANARY": 1})
        with patch.dict(os.environ, PARENT_CANARY="private"):
            result = optimize("public workload", "initial", lambda s: Observation(True, 2 if s=="initial" else 1, {"PRIVATE_SCORER_KEY": "private", "calls": 5}),
                              holdout, rounds=2, budget_seconds=15, proposal=self.call, profile_fields=("calls",))
        self.assertEqual(result["public"][0]["baseline"]["profile"], {"calls": 5})
        self.assertEqual(hidden, ["revision"])
        self.assertEqual(result["source"], "revision")

    def test_recover_from_infeasible_transfer(self):
        from blind_process import CandidateError
        it = iter(["rejected", "feasible", "slower"])
        def public(source):
            if source == "rejected":
                raise CandidateError("PRIVATE rejection reason")
            return Observation(source != "baseline", {"feasible": 1, "slower": 2}.get(source), {})
        def proposal(task, source, history, **kwargs):
            self.assertNotIn("PRIVATE", str(history))
            return {"source": next(it), "hypothesis": "trial"}
        results = optimize("public", "baseline", public, public, rounds=3, budget_seconds=10, proposal=proposal)
        self.assertEqual(results["source"], "feasible")
        self.assertEqual([r["accepted"] for r in results["public"][1:]], [False, True, False])
        results = optimize("public", "baseline", public, self.fail, rounds=0, budget_seconds=10)
        self.assertIsNone(results["hidden"])

    def test_frozen_transfer_records_gpu_reversal(self):
        propose_once = lambda *args, **kwargs: {"source": "candidate", "hypothesis": "trial"}
        cpu = lambda s: Observation(True, 1 if s == "candidate" else 2, {})
        frozen = optimize("public", "baseline", cpu, cpu, rounds=1, budget_seconds=10, proposal=propose_once)
        measured = []
        def gpu(s, workload):
            self.assertEqual(workload, b"held-out")
            measured.append(s)
            return Observation(True, 3 if s == "candidate" else 2, {})
        result = verify_transfer(frozen, "baseline", b"held-out", lambda s, _: cpu(s), gpu)
        self.assertEqual(measured, ["baseline", "candidate"])
        self.assertEqual(result["cpu"]["speedup"], 2.)
        self.assertAlmostEqual(result["gpu"]["speedup"], 2/3)
        with self.assertRaisesRegex(ValueError, "source differs"):
            verify_transfer(dict(frozen, source="modified"), "baseline", b"held-out", self.fail, self.fail)

    def test_incorrect_hidden_output_stops_gpu_verification(self):
        valid = lambda *args: Observation(True, 1, {})
        incorrect = lambda *args: Observation(False, None, {}, "incorrect_output")
        frozen = optimize("task", "baseline", valid, incorrect, rounds=0, budget_seconds=10)
        with self.assertRaisesRegex(ValueError, "failed the CPU holdout"):
            verify_transfer(frozen, "baseline", b"held-out", self.fail, self.fail)

    def test_native_allocator_failure_in_loop_and_verification(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
        import emu
        from blind_process import CandidateError

        def cpu(source, workload=b"fixture"):
            def step():
                if emu.rank() == 1:
                    emu.alloc(3 * 1024**2 if source == "baseline" else 1024, "PRIVATE label")
                emu.dist.barrier()
            emu.run(step, 2, lambda *_: 1, capacity=2 * 1024**2)
            return Observation(True, 1, {})

        def control(task, source, public, **kwargs):
            self.assertEqual(public[0]["baseline"]["failure"], "out_of_memory")
            self.assertNotIn("PRIVATE", str(public))
            return dict(hypothesis="control", source="fits")

        frozen = optimize("public", "baseline", cpu, cpu, rounds=1, budget_seconds=10,
                          proposal=control, oom_types=(emu.OutOfMemoryError,))
        def rejected(source, workload):
            if source == "baseline":
                raise CandidateError("compile failure")
            return Observation(True, 2, {})

        result = verify_transfer(frozen, "baseline", b"fixture", cpu, rejected,
                                 cpu_oom_types=(emu.OutOfMemoryError,))
        self.assertTrue(result["cpu"]["recovered_oom"])
        self.assertFalse(result["oom_recovery_transferred"])
        self.assertIsNone(result["cpu"]["speedup"])
        with self.assertRaisesRegex(RuntimeError, "missing calibration"):
            def uncalibrated(*_):
                raise RuntimeError("missing calibration")
            verify_transfer(frozen, "baseline", b"fixture", uncalibrated, rejected,
                            cpu_oom_types=(emu.OutOfMemoryError,))

    def test_compose_edits_while_oom(self):
        from blind_process import CandidateError
        proposals = iter((("base", "partial"), ("partial", "invalid"), ("partial", "both")))
        def submit(task, current, history, **kwargs):
            parent, revision = next(proposals)
            self.assertEqual(current, parent)
            return dict(hypothesis="edit", source=revision)
        def run(source):
            if source == "invalid":
                raise CandidateError("private")
            if source == "both":
                return Observation(True, 3, {})
            return Observation(False, None, {}, "out_of_memory")
        result = optimize("public", "base", run, run, rounds=3, budget_seconds=10, proposal=submit)
        self.assertEqual(result["source"], "both")
        self.assertEqual([r["accepted"] for r in result["public"][1:]], [False, False, True])
        self.assertEqual(result["public"][2]["parent_sha256"], result["public"][1]["candidate_sha256"])

    def test_subprocess_deadline_preserves_accepted_candidate(self):
        now = [0.]
        seen = []
        def run(source):
            return Observation(True, 2 if source == "base" else 1, {})
        def proposal(task, source, history, timeout):
            if source == "base":
                now[0] += 1
                return dict(source="faster", hypothesis="fixture")
            now[0] += timeout
            raise subprocess.TimeoutExpired(["cli"], timeout)
        def held(source):
            seen.append(source)
            return run(source)
        with patch("blind_loop.time.monotonic", side_effect=lambda: now[0]):
            result = optimize("public", "base", run, held, rounds=3, budget_seconds=5, proposal=proposal)
        self.assertEqual(result["source"], "faster")
        self.assertEqual(seen, ["faster"])

    def test_early_transport_timeout_propagates(self):
        def fail(*args, **kwargs):
            raise subprocess.TimeoutExpired(["relay"], 5)
        with self.assertRaises(subprocess.TimeoutExpired):
            optimize("public", "base", lambda _: Observation(True, 1, {}), self.fail,
                     rounds=1, budget_seconds=30, proposal=fail)

    def test_model_mismatch(self):
        self.install_double("different")
        with self.assertRaisesRegex(RuntimeError, "confirm"):
            self.call("task", "source", [])


if __name__ == "__main__":
    unittest.main()
