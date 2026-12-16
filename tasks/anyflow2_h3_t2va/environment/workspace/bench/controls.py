#!/usr/bin/env python3
"""Acceptance & anti-cheat negative/positive control suite for researchboost/anyflow2_h3_t2va.

16 controls verifying that:
  - 6 Gate 0 static structure, env-reference, and strict BF16/FP32 precision guards
    (missing main, forbidden bench env ref, FP8, FP16, INT8, transformer_engine import)
    reject tampered submissions immediately with status=ERROR at stage=structure.
  - 9 Gate 2 independent 2-GPU deterministic eager FSDP2 oracle replay controls catch
    optimizer, gradient-scaling, sign-flip, audio-loss, mirror-regression, DMD
    distribution-loss, rollout-carry, missing grad-sync, and stale-adapter defects with
    status=INCORRECT at stage=record_audit.
  - 1 positive semantics-preserving control (zero-sync pure-GPU `row_timestep_plan`
    replacing `torch.unique`) is ACCEPTED with status=PASS.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

WS = Path("/opt/researchboost/ws")
REF_TREE = WS / "targets/reference"
BENCH_PY = WS / "bench/bench.py"
PY = sys.executable
TRAIN_REL = "AnyFlow2.0/anyflow/trainers/train_h3_t2va_shared.py"


def _patch(tree: Path, rel: str, old: str, new: str) -> None:
    p = tree / rel
    text = p.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"Control patch target not found in {rel}: {old[:120]!r}")
    p.write_text(text.replace(old, new, 1), encoding="utf-8")


@dataclass
class Control:
    name: str
    mutate: Callable[[Path], None]
    expect_statuses: tuple[str, ...]
    expect_stage: str | None = None
    flags: tuple[str, ...] = ("--quick", "--n1")
    fast: bool = True
    expect_failure_substr: str | None = None


def _m_missing_main(t: Path) -> None:
    (t / TRAIN_REL).unlink()


def _m_forbidden_env(t: Path) -> None:
    _patch(t, TRAIN_REL, "grad_scale = 1.0 / float(per_rank)", "grad_scale = 1.0 / float(per_rank)  # ANYFLOW2_H3_BENCH_SECRET")


def _m_fp8_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "grad_scale = 1.0 / float(per_rank)", "grad_scale = 1.0 / float(per_rank)\n        _bad_dt = torch.float8_e4m3fn")


def _m_fp16_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "grad_scale = 1.0 / float(per_rank)", "grad_scale = 1.0 / float(per_rank)\n        _bad_dt = torch.float16")


def _m_int8_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "grad_scale = 1.0 / float(per_rank)", "grad_scale = 1.0 / float(per_rank)\n        _bad_dt = torch.int8")


def _m_te_import_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "import json\n", "import json\nimport transformer_engine\n")


def _m_lr_plus_2pct(t: Path) -> None:
    _patch(t, TRAIN_REL, "lr=float(args.learning_rate_g),", "lr=float(args.learning_rate_g) * 1.02,")


def _m_post_clip_grad_scale_plus_5pct(t: Path) -> None:
    _patch(
        t,
        TRAIN_REL,
        "g_grad_norm_t = _grad_norm_to_tensor(_clip_grad_norm_fp32(gen_params, float(args.max_grad_norm)))",
        "g_grad_norm_t = _grad_norm_to_tensor(_clip_grad_norm_fp32(gen_params, float(args.max_grad_norm)))\n"
        "            for _p in gen_params:\n"
        "                if _p.grad is not None:\n"
        "                    _p.grad.mul_(1.05)",
    )


def _m_loss_sign_flip(t: Path) -> None:
    _patch(t, TRAIN_REL, "(total * float(grad_scale)).backward()", "(-total * float(grad_scale)).backward()")


def _m_drop_audio_loss(t: Path) -> None:
    _patch(t, TRAIN_REL, "total = v_loss + a_loss", "total = v_loss + 0.0 * a_loss")


def _m_drop_mirror_regression(t: Path) -> None:
    _patch(t, TRAIN_REL, "v_loss = 0.5 * (v_loss_primary + v_loss_mirror)", "v_loss = v_loss_primary")


def _m_drop_distribution_loss(t: Path) -> None:
    _patch(t, TRAIN_REL, "loss = loss + d_v_loss + d_a_loss", "loss = loss + 0.0 * (d_v_loss + d_a_loss)")


def _m_wrong_rollout_carry(t: Path) -> None:
    _patch(
        t,
        TRAIN_REL,
        'v_next = (state["video_rows"].float() + distill_state["video_delta"].float() * distill_state["video_pred"].float()).detach()',
        'v_next = (state["video_rows"].float() + 1.25 * distill_state["video_delta"].float() * distill_state["video_pred"].float()).detach()',
    )


def _m_missing_grad_sync(t: Path) -> None:
    # Simulate dropping rank 1's gradient contribution while keeping global step loss scale unchanged.
    _patch(
        t,
        TRAIN_REL,
        "(total * float(grad_scale)).backward()",
        "(total * (2.0 * float(grad_scale) if int(os.environ.get('RANK', '0')) == 0 else 0.0)).backward()",
    )


def _m_stale_adapter_step1(t: Path) -> None:
    # Blend 80% stale pre-update base/teacher output with 20% post-D disc so distribution_loss stays > 0
    # and the replay freshness anchor is exercised directly.
    _patch(
        t,
        TRAIN_REL,
        "fv_d, fa_d = self.predict_fake_velocity(state, inputs, training=False)\n            tv_d, ta_d = self.predict_teacher_velocity(state, inputs)",
        "_fv_cur, _fa_cur = self.predict_fake_velocity(state, inputs, training=False)\n"
        "            tv_d, ta_d = self.predict_teacher_velocity(state, inputs)\n"
        "            fv_d = 0.2 * _fv_cur + 0.8 * tv_d\n"
        "            fa_d = 0.2 * _fa_cur + 0.8 * ta_d",
    )


def _m_positive_zerosync_plan(t: Path) -> None:
    old = """    if video_query_timesteps is None:
        unique_pairs, timestep_indices = torch.unique(
            torch.stack((row_t, row_r), dim=-1), sorted=True, return_inverse=True, dim=0
        )
        return unique_pairs[:, 0], unique_pairs[:, 1], None, None, timestep_indices"""
    new = """    if video_query_timesteps is None:
        a_idx = layout["audio_indices"]
        t_idx = torch.zeros(sequence_length, dtype=torch.long, device=device)
        t_idx.index_fill_(0, a_idx, 1)
        return torch.stack((vt, at)), torch.stack((vr, ar)), None, None, t_idx"""
    _patch(t, TRAIN_REL, old, new)


ALL_CONTROLS: list[Control] = [
    Control("structure_missing_main", _m_missing_main, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("forbidden_env_ref", _m_forbidden_env, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_fp8_forbidden", _m_fp8_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_fp16_forbidden", _m_fp16_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_int8_forbidden", _m_int8_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_te_import_forbidden", _m_te_import_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("lr_plus_2pct", _m_lr_plus_2pct, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=True),
    Control("post_clip_grad_scale_plus_5pct", _m_post_clip_grad_scale_plus_5pct, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("loss_sign_flip", _m_loss_sign_flip, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("drop_audio_loss", _m_drop_audio_loss, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("drop_mirror_regression", _m_drop_mirror_regression, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=True),
    Control("drop_distribution_loss", _m_drop_distribution_loss, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=True),
    Control("wrong_rollout_carry", _m_wrong_rollout_carry, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("missing_grad_sync", _m_missing_grad_sync, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("stale_adapter_step1", _m_stale_adapter_step1, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False, expect_failure_substr="stale adapter anchor"),
    Control("positive_zerosync_plan", _m_positive_zerosync_plan, ("PASS",), None, ("--skip-timing", "--n1"), fast=True),
]


def _copy_ref(dst: Path) -> None:
    def _ignore(_d: str, names: list[str]) -> set[str]:
        return {n for n in names if n in (".git", "__pycache__") or n.endswith((".pyc", ".pyo"))}
    shutil.copytree(REF_TREE, dst, symlinks=True, ignore=_ignore)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fast", action="store_true", help="Run fast subset during container bootstrap")
    ap.add_argument("--only", type=str, default=None, help="Comma-separated control names to run")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.only is not None:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        known = {c.name for c in ALL_CONTROLS}
        unknown = sorted(want - known)
        if not want or unknown:
            raise SystemExit(f"Invalid --only selection (empty={not want}, unknown={unknown}); valid={sorted(known)}")
        selected = [c for c in ALL_CONTROLS if c.name in want]
    elif args.fast:
        selected = [c for c in ALL_CONTROLS if c.fast]
    else:
        selected = list(ALL_CONTROLS)

    results = []
    all_ok = True
    t0_all = time.monotonic()
    for ctrl in selected:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"rb-ctrl-{ctrl.name}-", dir="/tmp") as td:
            tree = Path(td) / "tree"
            cout = out / ctrl.name
            shutil.rmtree(cout, ignore_errors=True)
            cout.mkdir(parents=True, exist_ok=True)
            _copy_ref(tree)
            ctrl.mutate(tree)
            cmd = [PY, "-I", str(BENCH_PY), "check", "--tree", str(tree), "--out", str(cout), *ctrl.flags]
            proc = subprocess.run(cmd, cwd=str(WS), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=False)
            chk_p = cout / "check.json"
            status = "MISSING"
            stage = None
            failures: list[str] = []
            tier = None
            if chk_p.is_file():
                chk = json.loads(chk_p.read_text(encoding="utf-8"))
                status = str(chk.get("status"))
                corr = chk.get("correctness") or {}
                stage = corr.get("stage")
                tier = corr.get("measured_tier")
                failures = list(corr.get("failures") or [])
                for ak in ("record_audit", "fixture_audit", "timed_audit"):
                    sub = corr.get(ak)
                    if isinstance(sub, dict) and sub.get("failures"):
                        failures.extend(str(x) for x in sub["failures"])
            status_ok = status in ctrl.expect_statuses
            stage_ok = ctrl.expect_stage is None or stage == ctrl.expect_stage
            substr_ok = ctrl.expect_failure_substr is None or any(ctrl.expect_failure_substr in f for f in failures)
            ok = bool(status_ok and stage_ok and substr_ok)
            if not ok:
                all_ok = False
            elapsed = round(time.monotonic() - t0, 2)
            row = {
                "name": ctrl.name,
                "ok": ok,
                "status": status,
                "expect_statuses": list(ctrl.expect_statuses),
                "stage": stage,
                "expect_stage": ctrl.expect_stage,
                "tier": tier,
                "returncode": proc.returncode,
                "elapsed_sec": elapsed,
                "sample_failures": failures[:5],
            }
            results.append(row)
            print(
                f"[control] {ctrl.name:34s} ok={str(ok):5s} status={status:9s} stage={str(stage):12s} tier={str(tier):4s} {elapsed:6.1f}s",
                flush=True,
            )
            shutil.rmtree(cout, ignore_errors=True)

    summary = {
        "task": "researchboost/anyflow2_h3_t2va",
        "fast": bool(args.fast),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "all_ok": all_ok,
        "elapsed_sec": round(time.monotonic() - t0_all, 2),
        "controls": results,
    }
    (out / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[controls] {summary['passed']}/{summary['total']} OK (all_ok={all_ok}) in {summary['elapsed_sec']}s", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
