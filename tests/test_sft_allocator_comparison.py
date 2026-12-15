"""Check rank and warm-up alignment of the SFT CPU/native phase comparison."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_unit"))
from check_allocator_run import summarize


class PhaseComparisonTest(unittest.TestCase):
    def test_three_step_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "allocator").mkdir()
            (work / "cand_allocator").mkdir()
            def write(path, value):
                (work / path).write_text(json.dumps(value))
            write("verification.json", dict(valid=True))
            write("cand_allocator/eval_result.json", dict(status="ok", n_steps_logged=3))
            switches = work / "switches.json"
            switches.write_text("{}")
            predictions = []
            for rank in range(16):
                predictions.append(dict(rank=rank, whole_stage=True, microbatches=8,
                                        switches_sha256=sha256(switches.read_bytes()).hexdigest(), steady_device_resident_bytes=100+rank,
                                        phase_transient_bytes=dict(schedule=20, optimizer=5)))
                for step in range(3):
                    for phase, increment in (("schedule", 23), ("optimizer", 7)):
                        before = dict(allocated=100+rank, reserved=256, total=512, free=256)
                        write(f"allocator/{rank}-{step}-{phase}.json",
                              dict(rank=rank, rollout=step, step=0, phase=phase, status="ok",
                                   before=before, after=before, peak_reserved=256,
                                   peak_allocated=before["allocated"]+(80 if step == 0 else increment)))
            log = work / "cpu.log"
            log.write_text("".join(map(json.dumps, predictions)))
            report = summarize(work, log, switches)
            rows = report["steady_phase_comparison"]
            self.assertEqual(len(rows), 64)
            self.assertEqual({r["rollout"] for r in rows}, {1, 2})
            for row in rows:
                expected = -3 if row["phase"] == "schedule" else -2
                self.assertEqual(row["allocated_peak_error_bytes"], expected)
                self.assertEqual(row["transient_error_bytes"], expected)
            switches.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "switches or training schedule"):
                summarize(work, log, switches)
            switches.write_text("{}")
            log.write_text("\n".join(map(json.dumps, predictions[:-1])))
            with self.assertRaisesRegex(ValueError, "all 16 ranks"):
                summarize(work, log, switches)
            (work / "allocator/1-1-schedule.json").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete per-rank"):
                summarize(work)


if __name__ == "__main__":
    unittest.main()
