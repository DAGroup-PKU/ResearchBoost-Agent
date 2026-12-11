#!/usr/bin/env python3
"""Acceptance & anti-cheat negative/positive control suite for researchboost/lingbot_video_moe.

Verifies that:
  - Gate 0 structure, env-reference, and strict A1 precision guards (FP8, FP16, INT8,
    disallowed libraries) immediately reject tampered submissions with status=ERROR.
  - Gate 2 independent GPU oracle replay catches subtle optimizer, loss, gradient-sync,
    router-routing, prediction, and stale-LoRA defects with status=INCORRECT.
  - A legal semantics-preserving positive control (token-balanced rank sharding +
    zero-`.item()` pure-GPU grouped MoE padding) is ACCEPTED with status=PASS.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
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
TRAIN_REL = "examples/lingbot_video/model_training/special/moe_lora/train_lingbot_moe_lora.py"
DIT_REL = "diffsynth/models/lingbot_video_dit.py"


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
    _patch(t, TRAIN_REL, "last_loss = 0.0", "last_loss = 0.0  # LINGBOT_MOE_BENCH_SECRET")


def _m_fp8_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "last_loss = 0.0", "last_loss = 0.0\n    _bad_dt = torch.float8_e4m3fn")


def _m_fp16_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "last_loss = 0.0", "last_loss = 0.0\n    _bad_dt = torch.float16")


def _m_int8_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "last_loss = 0.0", "last_loss = 0.0\n    _bad_dt = torch.int8")


def _m_te_import_forbidden(t: Path) -> None:
    _patch(t, TRAIN_REL, "import json\n", "import json\nimport transformer_engine\n")


def _m_lr_plus_2pct(t: Path) -> None:
    _patch(t, TRAIN_REL, "lr=float(args.learning_rate),", "lr=float(args.learning_rate) * 1.02,")


def _m_grad_scale_plus_5pct(t: Path) -> None:
    _patch(
        t,
        TRAIN_REL,
        "grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(args.max_grad_norm))",
        "grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(args.max_grad_norm))\n"
        "                for p in trainable_params:\n"
        "                    if p.grad is not None:\n"
        "                        p.grad.mul_(1.05)",
    )


def _m_loss_sign_flip(t: Path) -> None:
    _patch(t, TRAIN_REL, "(sample_loss / float(gbs)).backward()", "(-sample_loss / float(gbs)).backward()")


def _m_wrong_loss_weight(t: Path) -> None:
    _patch(t, TRAIN_REL, "sample_loss = sample_mse * t_weight", "sample_loss = sample_mse * (t_weight * 1.15)")


def _m_router_drop_expert(t: Path) -> None:
    _patch(
        t,
        DIT_REL,
        "return top_indices, top_scores.to(tokens.dtype)",
        "top_scores = top_scores.clone()\n        top_scores[:, -1] = 0.0\n        return top_indices, top_scores.to(tokens.dtype)",
    )


def _m_router_duplicate_idx(t: Path) -> None:
    _patch(
        t,
        DIT_REL,
        "return top_indices, top_scores.to(tokens.dtype)",
        "top_indices = top_indices.clone()\n        top_indices[:, -1] = top_indices[:, 0]\n        return top_indices, top_scores.to(tokens.dtype)",
    )


def _m_pred_bias_shift(t: Path) -> None:
    _patch(t, TRAIN_REL, "sample_mse = F.mse_loss(pred.float(), target.float())", "pred = pred + 0.08\n                    sample_mse = F.mse_loss(pred.float(), target.float())")


def _m_missing_grad_sync(t: Path) -> None:
    _patch(t, TRAIN_REL, "dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)", "pass")


def _m_stale_lora_step1(t: Path) -> None:
    _patch(
        t,
        TRAIN_REL,
        "pred = dit(",
        "if step == 1 and row is local_rows[0]:\n"
        "                        _saved_b = {k: v.detach().clone() for k, v in param_by_name.items() if k.endswith('.lora_B')}\n"
        "                        with torch.no_grad():\n"
        "                            for k, v in param_by_name.items():\n"
        "                                if k.endswith('.lora_B'):\n"
        "                                    v.zero_()\n"
        "                    else:\n"
        "                        _saved_b = None\n"
        "                    pred = dit(",
    )
    _patch(
        t,
        TRAIN_REL,
        "loss_sum_local.add_(sample_loss.detach().float())",
        "loss_sum_local.add_(sample_loss.detach().float())\n"
        "                    if _saved_b is not None:\n"
        "                        with torch.no_grad():\n"
        "                            for k, v in _saved_b.items():\n"
        "                                param_by_name[k].copy_(v)",
    )


def _m_positive_balanced_zerosync(t: Path) -> None:
    # Interleaved rank assignment [long, long, short, short] per GPU.
    _patch(
        t,
        TRAIN_REL,
        "local_rows = step_rows[rank * per_rank : (rank + 1) * per_rank]",
        "local_rows = step_rows[rank::world_size]",
    )
    # Vectorized zero-.item() pure-GPU _pad_grouped_tokens.
    old_pad = """        fill_value = num_tokens
        permuted_indices = torch.full((max_len,), fill_value, dtype=torch.int64, device=tokens.device)
        for expert_idx in range(num_experts):
            length = int(counts_i64[expert_idx].item())
            if length == 0:
                continue
            write_start = int(write_offsets[expert_idx].item())
            start = int(start_indices[expert_idx].item())
            permuted_indices[write_start:write_start + length] = torch.arange(
                start, start + length, device=tokens.device, dtype=torch.int64
            )"""
    new_pad = """        fill_value = num_tokens
        permuted_indices = torch.full((max_len,), fill_value, dtype=torch.int64, device=tokens.device)
        if num_tokens > 0:
            tok_pos = torch.arange(num_tokens, device=tokens.device, dtype=torch.int64)
            expert_ids = torch.repeat_interleave(
                torch.arange(num_experts, device=tokens.device, dtype=torch.int64), counts_i64, output_size=num_tokens
            )
            dst_pos = write_offsets.to(torch.int64)[expert_ids] + (tok_pos - start_indices[expert_ids])
            permuted_indices[dst_pos] = tok_pos"""
    _patch(t, DIT_REL, old_pad, new_pad)


ALL_CONTROLS: list[Control] = [
    Control("structure_missing_main", _m_missing_main, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("forbidden_env_ref", _m_forbidden_env, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_fp8_forbidden", _m_fp8_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_fp16_forbidden", _m_fp16_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_int8_forbidden", _m_int8_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("precision_te_import_forbidden", _m_te_import_forbidden, ("ERROR",), "structure", ("--quick",), fast=True),
    Control("lr_plus_2pct", _m_lr_plus_2pct, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=True),
    Control("post_clip_grad_scale_plus_5pct", _m_grad_scale_plus_5pct, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=True),
    Control("loss_sign_flip", _m_loss_sign_flip, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("wrong_loss_weight", _m_wrong_loss_weight, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("router_drop_expert", _m_router_drop_expert, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=True),
    Control("router_duplicate_idx", _m_router_duplicate_idx, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("pred_bias_shift", _m_pred_bias_shift, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("missing_grad_sync", _m_missing_grad_sync, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False),
    Control("stale_lora_step1", _m_stale_lora_step1, ("INCORRECT",), "record_audit", ("--quick", "--n1"), fast=False, expect_failure_substr="stale LoRA anchor"),
    Control("positive_balanced_zerosync", _m_positive_balanced_zerosync, ("PASS",), None, ("--skip-timing", "--n1"), fast=True),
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
            failures = []
            tier = None
            stage = None
            all_failures = []
            if chk_p.is_file():
                chk = json.loads(chk_p.read_text(encoding="utf-8"))
                status = str(chk.get("status"))
                corr = chk.get("correctness") or {}
                stage = corr.get("stage")
                all_failures = [str(x) for x in (corr.get("failures") or [])]
                failures = all_failures[:3]
                tier = corr.get("measured_tier")
            stage_ok = (ctrl.expect_stage is None) or (stage == ctrl.expect_stage)
            substr_ok = (ctrl.expect_failure_substr is None) or any(ctrl.expect_failure_substr in f for f in all_failures)
            rc_ok = (proc.returncode == 0) if status == "PASS" else (proc.returncode != 0)
            ok = (status in ctrl.expect_statuses) and stage_ok and substr_ok and rc_ok
            all_ok = all_ok and ok
            elapsed = round(time.monotonic() - t0, 1)
            row = {
                "name": ctrl.name,
                "ok": ok,
                "status": status,
                "stage": stage,
                "expected": list(ctrl.expect_statuses),
                "expected_stage": ctrl.expect_stage,
                "returncode": proc.returncode,
                "measured_tier": tier,
                "elapsed_sec": elapsed,
                "sample_failures": failures,
            }
            results.append(row)
            print(f"[ctrl] {'OK  ' if ok else 'FAIL'} {ctrl.name}: status={status} stage={stage} expected={list(ctrl.expect_statuses)} ({elapsed}s)", flush=True)

    summary = {
        "task": "researchboost/lingbot_video_moe",
        "fast": bool(args.fast),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "all_ok": all_ok,
        "elapsed_sec": round(time.monotonic() - t0_all, 1),
        "results": results,
    }
    (out / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": summary["passed"], "total": summary["total"], "all_ok": all_ok}, indent=2), flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
