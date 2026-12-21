#!/usr/bin/env python3
"""Tests for goal/export_case_trace.sh & goal/export_case_trace.py across Codex, Claude Code, and Antigravity."""
from __future__ import annotations

import gzip
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "goal" / "export_case_trace.sh"

FAKE_SECRETS = [
    "sk-ant-api03-TESTSECRETKEY1234567890abcdef",
    "sk-proj-TESTSECRETKEY1234567890abcdefghij",
    "ghp_TESTGITHUBTOKEN1234567890abcdef",
    "hf_TESTHUGGINGFACETOKEN1234567890abcd",
    "AIzaSyTESTGOOGLEAPIKEY1234567890abcdefg",
    "ya29.a0TESTGOOGLEOAUTHTOKEN1234567890abcdef",
    "AKIAIOSFODNN7EXAMPLE",
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "192.168.0.30",
    "10.36.1.5",
    "100.121.12.1",
    "/home/secretuser",
    "/cpfs01/secretuser",
]


def _seed_common_workspace(work: Path, task: str) -> Path:
    t = work / task
    (t / "ws" / "runs" / "clawo-final" / "latest").mkdir(parents=True)
    (t / "clawo").mkdir(parents=True)
    (work / f"{task}_formulation").mkdir(parents=True)

    (t / "ws" / "WORK_LOG.md").write_text(
        f"# WORK_LOG — {task}\n\n"
        "## Round 0: Baseline profile\n"
        "Ran at /home/secretuser/work and relay https://alice:topsecret@192.168.0.30:19873/v1.\n\n"
        "## Round 1: Fused kernel (INCORRECT / OOM)\n"
        "Full check c01: ERROR in gate 2 (OOM). Reverted.\n\n"
        "## Round 2: Fixed kernel PASS 3.45x\n"
        "PASS N1 at 3.45x with OPENAI_API_KEY=sk-proj-TESTSECRETKEY1234567890abcdefghij.\n",
        encoding="utf-8",
    )
    (work / f"{task}_formulation" / "SUPERVISOR.md").write_text(
        "# Supervisor log\n"
        "- Host /cpfs01/secretuser/code/rb_work/demo via 10.36.1.5 and 100.121.12.1\n"
        "- Auth header Bearer sk-ant-api03-TESTSECRETKEY1234567890abcdef\n"
        "- Final verdict: PASS 3.45x N1\n",
        encoding="utf-8",
    )
    (t / "ws" / "runs" / "clawo-final" / "latest" / "check.json").write_text(
        json.dumps({
            "status": "PASS",
            "final": True,
            "evaluator_sha256": "deadbeef" * 8,
            "source_digest": "cafebabe" * 8,
            "performance": {"speedup": 3.4512, "reference_s": 10.0, "candidate_s": 2.8975},
            "correctness": {"tier": "N1", "verdict": "equivalent"},
            "host_path": f"/cpfs01/secretuser/rb_work/{task}/ws",
        }),
        encoding="utf-8",
    )
    (t / "clawo" / "judge.sha256").write_text("0123456789abcdef  bench/bench.py\n", encoding="utf-8")
    (t / "ws" / "FINAL.json").write_text(json.dumps({"tree": "repo", "config": "switches/r2.json"}), encoding="utf-8")
    return t


class ExportCaseTraceTests(unittest.TestCase):
    def _assert_no_leaks(self, out_dir: Path, tarball: Path) -> None:
        all_texts: list[str] = []
        for p in out_dir.rglob("*"):
            if not p.is_file():
                continue
            self.assertNotIn(p.name, {"auth.json", ".credentials.json", "antigravity-oauth-token"})
            if p.suffix == ".gz":
                all_texts.append(gzip.open(p, "rt", encoding="utf-8").read())
            else:
                all_texts.append(p.read_text(encoding="utf-8"))
        blob = "\n".join(all_texts)
        for secret in FAKE_SECRETS:
            self.assertNotIn(secret, blob, f"Leaked sensitive string: {secret}")
        self.assertNotIn("topsecret", blob)
        self.assertTrue(tarball.is_file())
        with tarfile.open(tarball, "r:gz") as tf:
            names = tf.getnames()
            self.assertTrue(any(n.endswith("/trace.json") for n in names))
            self.assertTrue(any(n.endswith("/TRACE.md") for n in names))
            self.assertTrue(any(n.endswith("/WORK_LOG.md") for n in names))
            self.assertTrue(any(n.endswith("/SUPERVISOR.md") for n in names))
            self.assertTrue(any(n.endswith("/final_check.json") for n in names))
            self.assertTrue(any(n.endswith(".sanitized.jsonl.gz") for n in names))

    def test_codex_engine_export_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            t = _seed_common_workspace(work, "demo-codex")
            sess_dir = t / "home" / ".codex" / "sessions" / "2026" / "12" / "20"
            sess_dir.mkdir(parents=True)
            # Credential file that must NEVER be exported
            (t / "home" / ".codex" / "auth.json").write_text('{"access_token":"sk-proj-DO_NOT_EXPORT"}', encoding="utf-8")
            huge_stdout = "X" * 40_000 + " hf_TESTHUGGINGFACETOKEN1234567890abcd " + "Y" * 100
            lines = [
                {"timestamp": "2026-12-20T10:00:00Z", "type": "turn_context", "payload": {"model": "gpt-6.3-astra"}},
                {"timestamp": "2026-12-20T10:01:00Z", "type": "response_item", "payload": {"type": "function_call", "name": "shell_command", "arguments": "ghp_TESTGITHUBTOKEN1234567890abcdef"}},
                {"timestamp": "2026-12-20T10:02:00Z", "type": "response_item", "payload": {"type": "function_call_output", "output": huge_stdout}},
                {"timestamp": "2026-12-20T10:05:00Z", "type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "Done with AKIAIOSFODNN7EXAMPLE"}},
                {"timestamp": "2026-12-20T10:15:00Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 50000, "cached_input_tokens": 40000, "output_tokens": 2500, "reasoning_output_tokens": 800}}}},
            ]
            (sess_dir / "rollout-2026-12-20.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            res = subprocess.run([str(SCRIPT), "demo-codex"], env={"WORK": str(work), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            out_dir = t / "rba-trace"
            tarball = t / "demo-codex-rba-trace.tar.gz"
            self._assert_no_leaks(out_dir, tarball)

            trace = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual(trace["schema"], "rba-trace@1")
            self.assertEqual(trace["engines"], ["codex"])
            self.assertEqual(trace["models"], ["gpt-6.3-astra"])
            self.assertEqual(trace["final_verdict"]["speedup"], 3.4512)
            self.assertEqual(trace["telemetry"]["input_tokens"], 50000)
            self.assertEqual(trace["telemetry"]["cached_input_tokens"], 40000)
            self.assertEqual(trace["telemetry"]["tool_calls_by_name"]["shell_command"], 1)
            self.assertEqual(trace["telemetry"]["elapsed_minutes"], 15.0)
            self.assertEqual(trace["redaction_report"]["residual_secret_hits"], 0)
            # Default export is 100% lossless (no truncation of tool outputs or code writes)
            self.assertEqual(trace["redaction_report"]["counts"].get("truncated_blobs", 0), 0)
            sanitized_gz = out_dir / "sessions" / "01-codex.sanitized.jsonl.gz"
            decompressed = gzip.open(sanitized_gz, "rt", encoding="utf-8").read()
            self.assertIn("X" * 40_000, decompressed)
            self.assertNotIn("... [truncated ", decompressed)
            self.assertEqual([r["outcome"] for r in trace["rounds"]], ["baseline", "failed_or_reverted", "pass"])

    def test_claude_engine_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            t = _seed_common_workspace(work, "demo-claude")
            proj = t / "home" / ".claude" / "projects" / "-work-demo-claude"
            proj.mkdir(parents=True)
            (t / "home" / ".claude" / ".credentials.json").write_text('{"claudeAiOauth":{"accessToken":"secret"}}', encoding="utf-8")
            jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
            lines = [
                {"timestamp": "2026-12-20T11:00:00Z", "type": "user", "sessionId": "s1", "message": {"role": "user", "content": f"Token {jwt}"}},
                {"timestamp": "2026-12-20T11:10:00Z", "type": "assistant", "sessionId": "s1", "message": {
                    "id": "msg_1", "role": "assistant", "model": "claude-opus-5-5",
                    "usage": {"input_tokens": 1000, "cache_read_input_tokens": 9000, "output_tokens": 450},
                    "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "echo AIzaSyTESTGOOGLEAPIKEY1234567890abcdefg"}}],
                }},
            ]
            (proj / "session-1.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            res = subprocess.run([str(SCRIPT), str(t)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self._assert_no_leaks(t / "rba-trace", t / "demo-claude-rba-trace.tar.gz")
            trace = json.loads((t / "rba-trace" / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual(trace["engines"], ["claude"])
            self.assertEqual(trace["models"], ["claude-opus-5-5"])
            self.assertEqual(trace["telemetry"]["llm_requests"], 1)
            self.assertEqual(trace["telemetry"]["input_tokens"], 10000)
            self.assertEqual(trace["telemetry"]["cached_input_tokens"], 9000)
            self.assertEqual(trace["telemetry"]["tool_calls_by_name"]["Bash"], 1)

    def test_agy_engine_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            t = _seed_common_workspace(work, "demo-agy")
            logs = t / "home" / ".gemini" / "antigravity-cli" / "brain" / "conv-abc" / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            (t / "home" / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").write_text("ya29.a0SECRET", encoding="utf-8")
            lines = [
                {"timestamp": "2026-12-20T12:00:00Z", "role": "model", "model": "gemini-4-neon",
                 "usage": {"input_tokens": 12000, "cached_input_tokens": 8000, "output_tokens": 600, "reasoning_tokens": 200},
                 "tool_calls": [{"name": "run_command", "args": {"CommandLine": "echo ya29.a0TESTGOOGLEOAUTHTOKEN1234567890abcdef"}}]},
                {"timestamp": "2026-12-20T12:20:00Z", "role": "model", "model": "gemini-4-neon",
                 "usage": {"input_tokens": 14000, "cached_input_tokens": 10000, "output_tokens": 700, "reasoning_tokens": 300},
                 "tool_calls": [{"name": "edit_file", "args": {"Path": "/home/secretuser/a.py"}}]},
            ]
            (logs / "transcript.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            res = subprocess.run([str(SCRIPT), str(t)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self._assert_no_leaks(t / "rba-trace", t / "demo-agy-rba-trace.tar.gz")
            trace = json.loads((t / "rba-trace" / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual(trace["engines"], ["agy"])
            self.assertEqual(trace["models"], ["gemini-4-neon"])
            self.assertEqual(trace["telemetry"]["llm_requests"], 2)
            self.assertEqual(trace["telemetry"]["tool_calls_total"], 2)
            self.assertEqual(trace["telemetry"]["elapsed_minutes"], 20.0)

    def test_agy_prefers_transcript_full_and_parses_top_level_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            t = _seed_common_workspace(work, "demo-agy-full")
            logs = t / "home" / ".gemini" / "antigravity-cli" / "brain" / "conv-full" / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            compact_lines = [
                {"step_index": 0, "created_at": "2026-12-20T12:00:00Z", "type": "PLANNER_RESPONSE",
                 "model": "gemini-4-neon-xhigh", "input_tokens": 1000, "cache_read_tokens": 5000, "output_tokens": 200,
                 "truncated_fields": ["content"], "content": "COMPACT_TRUNCATED_MARKER"},
            ]
            full_payload = "FULL_LOSSLESS_PAYLOAD_" + ("Z" * 20_000)
            full_lines = [
                {"step_index": 0, "created_at": "2026-12-20T12:00:00Z", "type": "PLANNER_RESPONSE",
                 "model": "gemini-4-neon-xhigh", "input_tokens": 1000, "cache_read_tokens": 5000, "output_tokens": 200,
                 "tool_calls": [{"name": "run_command", "args": {"CommandLine": "echo hi"}}]},
                {"step_index": 1, "created_at": "2026-12-20T12:15:00Z", "type": "GENERIC",
                 "content": full_payload},
                {"step_index": 2, "created_at": "2026-12-20T12:30:00Z", "type": "PLANNER_RESPONSE",
                 "model": "gemini-4-neon-xhigh", "input_tokens": 2000, "cache_read_tokens": 8000, "output_tokens": 300,
                 "content": "Final summary"},
            ]
            (logs / "transcript.jsonl").write_text("\n".join(json.dumps(x) for x in compact_lines) + "\n", encoding="utf-8")
            (logs / "transcript_full.jsonl").write_text("\n".join(json.dumps(x) for x in full_lines) + "\n", encoding="utf-8")

            res = subprocess.run([str(SCRIPT), str(t)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self._assert_no_leaks(t / "rba-trace", t / "demo-agy-full-rba-trace.tar.gz")
            trace = json.loads((t / "rba-trace" / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual(trace["engines"], ["agy"])
            self.assertEqual(trace["models"], ["gemini-4-neon-xhigh"])
            self.assertEqual(trace["telemetry"]["session_count"], 1)
            self.assertEqual(trace["telemetry"]["llm_requests"], 2)
            self.assertEqual(trace["telemetry"]["input_tokens"], 3000)
            self.assertEqual(trace["telemetry"]["cached_input_tokens"], 13000)
            self.assertEqual(trace["telemetry"]["output_tokens"], 500)
            self.assertEqual(trace["telemetry"]["tool_calls_by_name"]["run_command"], 1)
            self.assertEqual(trace["telemetry"]["elapsed_minutes"], 30.0)
            decompressed = gzip.open(t / "rba-trace" / "sessions" / "01-agy.sanitized.jsonl.gz", "rt", encoding="utf-8").read()
            self.assertIn(full_payload, decompressed)
            self.assertNotIn("COMPACT_TRUNCATED_MARKER", decompressed)

            # Passing an external logs dir via --extra-session must also skip compact transcript.jsonl
            extra_logs = work / "external_agy_logs"
            extra_logs.mkdir(parents=True)
            (extra_logs / "transcript.jsonl").write_text("\n".join(json.dumps(x) for x in compact_lines) + "\n", encoding="utf-8")
            (extra_logs / "transcript_full.jsonl").write_text("\n".join(json.dumps(x) for x in full_lines) + "\n", encoding="utf-8")
            extra_out = t / "rba-trace-extra"
            res2 = subprocess.run(
                [str(SCRIPT), str(t), "--out", str(extra_out), "--extra-session", str(extra_logs)],
                capture_output=True, text=True,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            trace2 = json.loads((extra_out / "trace.json").read_text(encoding="utf-8"))
            self.assertEqual(trace2["telemetry"]["session_count"], 2)
            decompressed2 = gzip.open(extra_out / "sessions" / "02-agy.sanitized.jsonl.gz", "rt", encoding="utf-8").read()
            self.assertIn(full_payload, decompressed2)
            self.assertNotIn("COMPACT_TRUNCATED_MARKER", decompressed2)


if __name__ == "__main__":
    unittest.main()
