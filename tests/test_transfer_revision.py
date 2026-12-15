"""Exercise a cumulative native multi-file patch through RBA selection and frozen verification."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from blind_loop import Observation, optimize, verify_transfer
from transfer_revision import revision, tree_digest, tree_evaluator, tree_proposal


class RevisionTest(unittest.TestCase):
    def test_multifile_freeze(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "framework.py").write_text("WIDTH = 1\n")
            (root / "switches.json").write_text("{}\n")
            digest = tree_digest(root)
            base = revision(digest)
            changed = revision(digest, """diff --git a/framework.py b/framework.py
--- a/framework.py
+++ b/framework.py
@@ -1 +1 @@
-WIDTH = 1
+WIDTH = 2
diff --git a/switches.json b/switches.json
--- a/switches.json
+++ b/switches.json
@@ -1 +1 @@
-{}
+{"enabled": true}
""")
            verified = []
            def run(path, workload=None):
                if workload is not None:
                    verified.append((tree_digest(path), workload))
                enabled = (path / "switches.json").read_text() == '{"enabled": true}\n'
                self.assertEqual(enabled, (path / "framework.py").read_text() == "WIDTH = 2\n")
                return Observation(True, 1 if enabled else 2, {})
            score = tree_evaluator(root, digest, run)
            steps = iter([{"action": "list"}, {"action": "search", "text": "WIDTH"},
                          {"action": "read", "path": "framework.py"}, {"patch": json.loads(changed)["patch"]}])
            def scripted(context, current, feedback, timeout):
                views = context["source_views"]
                if len(views) == 3:
                    self.assertEqual(views[0]["response"]["items"], ["framework.py", "switches.json"])
                    self.assertEqual(views[1]["response"]["items"][0]["line"], 1)
                    self.assertEqual(views[2]["response"]["text"], "WIDTH = 1\n")
                return dict(hypothesis="fixture", source=json.dumps(next(steps)))
            selected = optimize("public", base, score, score, rounds=1, budget_seconds=30,
                                proposal=tree_proposal(root, digest, scripted))
            requests = iter([{"action": "read", "path": "framework.py", "tree": "current"},
                             {"action": "read", "path": "framework.py"}])
            def inspect_revision(context, current, feedback, timeout):
                views = context["source_views"]
                if len(views) == 2:
                    self.assertEqual([v["response"]["text"] for v in views],
                                     ["WIDTH = 2\n", "WIDTH = 1\n"])
                    return dict(hypothesis="fixture", source=json.dumps({"patch": json.loads(current)["patch"]}))
                return dict(hypothesis="fixture", source=json.dumps(next(requests)))
            again = tree_proposal(root, digest, inspect_revision)("public", selected["source"], [], timeout=30)
            self.assertEqual(again["source"], changed)
            result = verify_transfer(selected, base, b"fixed", score, score)
            self.assertEqual(result["gpu"]["speedup"], 2)
            self.assertEqual(result["gpu"]["baseline"]["tree_sha256"], digest)
            self.assertEqual(result["gpu"]["candidate"]["tree_sha256"], verified[1][0])
            self.assertNotIn("tree_sha256", json.dumps(selected["public"]))
            with self.assertRaisesRegex(ValueError, "Worker source tree differs"):
                tree_evaluator(root, digest, lambda *_: Observation(True, 1, {}, tree_sha256=digest))(changed)
            def oom(*_):
                raise MemoryError()
            failed = tree_evaluator(root, digest, oom, oom_types=(MemoryError,))(base)
            self.assertEqual((failed.failure, failed.tree_sha256), ("out_of_memory", digest))
            with self.assertRaisesRegex(ValueError, "source tree differs"):
                verify_transfer(selected, base, b"fixed", score,
                                lambda *_: Observation(True, 1, {}, tree_sha256=digest))

            self.assertEqual(verified[:2], verified[2:4])
            self.assertNotEqual(verified[0][0], verified[1][0])
            self.assertEqual(tree_digest(root), digest)
            (root / "framework.py").write_text("changed upstream\n")
            with self.assertRaisesRegex(RuntimeError, "pinned"):
                score(changed)


if __name__ == "__main__":
    unittest.main()
