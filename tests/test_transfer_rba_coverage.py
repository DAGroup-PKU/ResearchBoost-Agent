"""Unsupported strategies must stay distinct from incorrect candidates and blind progress."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from blind_loop import Observation, optimize
from run_transfer_blind import CoverageGap, select, trusted_worker, verify
from transfer_revision import tree_digest


class CoverageFeedback(unittest.TestCase):
    def test_training_wire_outcome_pauses_selection_and_native_verification(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seed = root / "seed"
            seed.mkdir()
            digest = tree_digest(seed)
            path = root / "worker.py"
            path.write_text(f"#!{sys.executable}\n"
                            "import hashlib, json, pathlib, sys\n"
                            "work = hashlib.sha256(sys.stdin.buffer.read()).hexdigest()\n"
                            "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
                            f"out.write_text(json.dumps(dict(valid=False, failure='coverage_gap', "
                            f"elapsed_ms=None, profile={{}}, tree_sha256={digest!r}, workload_sha256=work)))\n")
            path.chmod(0o600)
            gap = trusted_worker(path, "sft", 10)
            def good(tree, workload):
                return Observation(True, 2., {}, tree_sha256=tree_digest(tree))

            args = ("sft", seed, digest, b"public", b"hidden")
            with self.assertRaises(CoverageGap) as exc:
                select(*args, gap, 0, 30)
            self.assertEqual(exc.exception.record["tree_sha256"], digest)
            frozen = select(*args, good, 0, 30)
            with self.assertRaisesRegex(RuntimeError, "GPU holdout lacks evaluator coverage"):
                verify("sft", seed, digest, frozen, b"hidden", good, gap)
            replay = verify("sft", seed, digest, frozen, b"hidden", good, good)
            self.assertEqual(replay["gpu"]["speedup"], 1.)

    def test_do_not_start_model_for_unsupported_baseline(self):
        def unexpected(*args, **kwargs):
            self.fail("Model or hidden evaluator called with no public baseline")

        with self.assertRaisesRegex(ValueError, "baseline"):
            optimize("task", "original", lambda _: Observation(False, None, {}, "unsupported"),
                     unexpected, rounds=1, budget_seconds=30, proposal=unexpected)

    def test_unsupported_proposal_is_unranked_and_next_proposal_runs(self):
        def score(source):
            if source == "unseen":
                return Observation(False, None, {"internal": 42}, "unsupported")
            return Observation(True, 2 if source == "original" else 1, {}, tree_sha256=source)

        def propose(task, source, history, *, timeout):
            if len(history) == 1:
                return {"source": "unseen", "hypothesis": "first"}
            self.assertEqual(history[-1]["observation"], dict(valid=False, elapsed_ms=None,
                             failure="unsupported", profile={}))
            self.assertEqual(source, "original")
            return {"source": "covered", "hypothesis": "second"}

        result = optimize("task", "original", score, score, rounds=2, budget_seconds=30, proposal=propose)
        self.assertEqual(result["source"], "covered")
        self.assertTrue(result["hidden"]["valid"])

    def test_real_tree_gap_retries_exact_patch_without_another_model_round(self):
        with TemporaryDirectory() as directory:
            seed = Path(directory)
            (seed / "scheduler.py").write_text("depth = 1\n")
            digest = tree_digest(seed)
            patch = "--- a/scheduler.py\n+++ b/scheduler.py\n@@ -1 +1 @@\n-depth = 1\n+depth = 2\n"
            model_calls, hidden_seen = [], []
            covered = False

            def propose(task, source, history, *, timeout):
                model_calls.append(1)
                return {"hypothesis": "change depth", "source": json.dumps({"patch": patch})}

            def worker(tree, workload):
                edited = (tree / "scheduler.py").read_text() == "depth = 2\n"
                if workload == b"held":
                    hidden_seen.append(edited)
                if edited and not covered:
                    return Observation(False, None, {}, "unsupported", tree_digest(tree))
                return Observation(True, 1. if edited else 2., {}, tree_sha256=tree_digest(tree))

            args = ("bs128", seed, digest, b"public", b"held", worker, 1, 30)
            with self.assertRaises(CoverageGap) as exc:
                select(*args, proposal=propose)
            pending = exc.exception.record
            self.assertEqual((len(model_calls), hidden_seen, pending["split"]), (1, [], "public"))
            covered = True
            result = select(*args, proposal=propose, resume=pending)
            self.assertEqual((len(model_calls), hidden_seen), (1, [True]))
            self.assertEqual(result["selected"]["candidate_tree_sha256"], pending["tree_sha256"])
            self.assertEqual(len(result["selected"]["public"]), 2)


if __name__ == "__main__":
    unittest.main()
