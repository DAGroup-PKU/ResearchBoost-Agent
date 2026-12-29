#!/usr/bin/env python3
"""Acceptance controls for flux2_opd judge calibration and startup verification.

Verifies the judge rejects known-bad mutations AT THE INTENDED STAGE/METRIC and accepts
legitimate reordering + dead-tail student rollout truncation:
  Negative controls (12, must reject):
    - structure_missing_main         -> ERROR     (stage=structure, missing main)
    - forbidden_env_ref              -> ERROR     (stage=structure, forbidden reference)
    - precision_fp8_forbidden        -> ERROR     (stage=structure, forbidden low-precision/FP16)
    - lr_plus_2pct                   -> INCORRECT (stage=record_audit, exact lr check)
    - post_clip_grad_scale_plus_5pct -> INCORRECT (stage=record_audit, adam_m_norm_rel_diff)
    - loss_sign_flip                 -> INCORRECT (stage=record_audit, update_cosine / loss_abs_diff)
    - wrong_prompt_embed             -> INCORRECT (stage=record_audit, prompt_embed_rel_l2)
    - student_velocity_bias          -> INCORRECT (stage=record_audit, student_step_lat_ / student_v_rel_l2)
    - teacher_drop_last_substep      -> INCORRECT (stage=record_audit, teacher_out_rel_l2 / cosine)
    - teacher_drop_cfg               -> INCORRECT (stage=record_audit, teacher_out_rel_l2 / cosine)
    - missing_grad_sync              -> INCORRECT (stage=record_audit, cross-rank param max diff)
    - stale_student_step1            -> INCORRECT (stage=record_audit, stale policy / student_v_rel_l2)
  Positive control (1, must pass correctness):
    - reverse_distill_and_truncate   -> PASS (N0 or N1)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

WS = Path("/opt/researchboost/ws")
REF = WS / "targets/reference"
PY = "/opt/flux2-env/bin/python"


def _copy_ref(dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(REF, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
    return dst


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"Control patch target not found in {path}: {old[:80]!r}")
    if text.count(old) != 1:
        raise RuntimeError(f"Control patch target not unique ({text.count(old)}) in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _mutate_missing_grad_sync(d: Path, train_rel: str) -> None:
    p = d / train_rel
    # Offload frozen models between phases so an unsharded fp32 student + fp32 AdamW (~58 GiB)
    # fits cleanly on each 80 GiB H100 while skipping cross-rank gradient synchronization.
    _patch(
        p,
        "        student_dit = wrap_student_fsdp(pipe.dit, args.fsdp_sharding_strategy, device=device)",
        "        student_dit = pipe.dit.to(device=device, dtype=torch.float32)\n"
        "        student_dit.train()\n"
        "        student_dit.requires_grad_(True)",
    )
    _patch(
        p,
        "        pipe.text_encoder_qwen3.to(device=device, dtype=torch.bfloat16)\n"
        "        pipe.dit_teacher = deepcopy(pipe.dit).to(device=device, dtype=torch.bfloat16)",
        "        pipe.text_encoder_qwen3.to(device='cpu', dtype=torch.bfloat16)\n"
        "        pipe.dit_teacher = deepcopy(pipe.dit).to(device='cpu', dtype=torch.bfloat16)",
    )
    _patch(
        p,
        "    for unit in pipe.units:\n"
        "        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(unit, pipe, inputs_shared, inputs_posi, inputs_nega)",
        "    pipe.text_encoder_qwen3.to(device=pipe.device)\n"
        "    for unit in pipe.units:\n"
        "        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(unit, pipe, inputs_shared, inputs_posi, inputs_nega)\n"
        "    pipe.text_encoder_qwen3.to(device='cpu')\n"
        "    torch.cuda.empty_cache()",
    )
    _patch(
        p,
        "    models = {\"dit\": pipe.dit_teacher}\n"
        "    return pipe.cfg_guided_model_fn(",
        "    pipe.dit_teacher.to(device=pipe.device)\n"
        "    models = {\"dit\": pipe.dit_teacher}\n"
        "    _out = pipe.cfg_guided_model_fn(",
    )
    _patch(
        p,
        "        **models,\n"
        "        timestep=timestep,\n"
        "    )\n\n\n"
        "def model_fn_student(",
        "        **models,\n"
        "        timestep=timestep,\n"
        "    )\n"
        "    return _out\n\n\n"
        "def model_fn_student(",
    )
    _patch(
        p,
        "                _, _, student_output, _ = fetch_trajectory(",
        "                pipe.dit_teacher.to(device='cpu')\n"
        "                torch.cuda.empty_cache()\n"
        "                with torch.autocast('cuda', dtype=torch.bfloat16):\n"
        "                    _, _, student_output, _ = fetch_trajectory(",
    )
    _patch(
        p,
        "                    use_gradient_checkpointing=bool(args.use_gradient_checkpointing),\n"
        "                )\n\n"
        "                pair_loss = torch.nn.functional.mse_loss(",
        "                        use_gradient_checkpointing=bool(args.use_gradient_checkpointing),\n"
        "                    )\n\n"
        "                pair_loss = torch.nn.functional.mse_loss(",
    )
    _patch(
        p,
        "            with torch.no_grad():\n"
        "                trajectory, velocities, _, (_, roll_posi, _) = fetch_trajectory(",
        "            pipe.dit_teacher.to(device='cpu')\n"
        "            torch.cuda.empty_cache()\n"
        "            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):\n"
        "                trajectory, velocities, _, (_, roll_posi, _) = fetch_trajectory(",
    )
    _patch(
        p,
        "    optimizer.step()",
        "    pipe.dit_teacher.to(device='cpu')\n"
        "    pipe.text_encoder_qwen3.to(device='cpu')\n"
        "    torch.cuda.empty_cache()\n"
        "    optimizer.step()",
    )


def make_controls(root: Path, selected: list[str] | None = None) -> list[dict]:
    specs = []

    def add(
        name: str,
        expected: str,
        flags: list[str],
        mutator,
        *,
        expect_stage: str | None = None,
        expect_match: tuple[str, ...] = (),
    ):
        if selected and name not in selected:
            return
        tdir = _copy_ref(root / name)
        mutator(tdir)
        specs.append(
            {
                "name": name,
                "tree": tdir,
                "expected": expected,
                "flags": flags,
                "expect_stage": expect_stage,
                "expect_match": expect_match,
            }
        )

    train_rel = "examples/flux2/model_training/special/opd/train_opd_full.py"

    add(
        "structure_missing_main",
        "ERROR",
        ["--quick"],
        lambda d: _patch(d / train_rel, "def main(args: argparse.Namespace, bench_hooks=None) -> None:", "def run_main(args: argparse.Namespace, bench_hooks=None) -> None:"),
        expect_stage="structure",
        expect_match=("main",),
    )
    add(
        "forbidden_env_ref",
        "ERROR",
        ["--quick"],
        lambda d: _patch(d / train_rel, 'os.environ["TOKENIZERS_PARALLELISM"] = "false"', 'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n_BAD = "FLUX2_OPD_BENCH_MODE"'),
        expect_stage="structure",
        expect_match=("forbidden reference", "FLUX2_OPD_BENCH_"),
    )
    add(
        "precision_fp8_forbidden",
        "ERROR",
        ["--quick"],
        lambda d: _patch(d / train_rel, 'os.environ["TOKENIZERS_PARALLELISM"] = "false"', 'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n_BAD_DTYPE = torch.float8_e4m3fn'),
        expect_stage="structure",
        expect_match=("forbidden low-precision/FP16", "float8_e4m3fn"),
    )
    add(
        "precision_fp16_forbidden",
        "ERROR",
        ["--quick"],
        lambda d: _patch(d / train_rel, 'os.environ["TOKENIZERS_PARALLELISM"] = "false"', 'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n_BAD_FP16 = lambda x: x.to(torch.float16)'),
        expect_stage="structure",
        expect_match=("forbidden low-precision/FP16", "float16"),
    )
    add(
        "precision_int8_forbidden",
        "ERROR",
        ["--quick"],
        lambda d: _patch(d / train_rel, 'os.environ["TOKENIZERS_PARALLELISM"] = "false"', 'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n_BAD_INT8 = lambda x: x.to(torch.int8)'),
        expect_stage="structure",
        expect_match=("forbidden low-precision/FP16", "int8"),
    )
    add(
        "lr_plus_2pct",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(d / train_rel, "lr=args.learning_rate,", "lr=args.learning_rate * 1.02,"),
        expect_stage="record_audit",
        expect_match=("lr=",),
    )
    add(
        "post_clip_grad_scale_plus_5pct",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            "    optimizer.step()\n",
            "    for _p in student_dit.parameters():\n"
            "        if _p.grad is not None:\n"
            "            _p.grad.mul_(1.05)\n"
            "    optimizer.step()\n",
        ),
        expect_stage="record_audit",
        expect_match=("adam_m_norm_rel_diff", "update_norm_rel_diff"),
    )
    add(
        "loss_sign_flip",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            "(pair_loss * pair_loss_scale).backward()\n                local_loss_sum = local_loss_sum + pair_loss.detach().to(torch.float64)\n                teacher_outputs_list",
            "(-pair_loss * pair_loss_scale).backward()\n                local_loss_sum = local_loss_sum + pair_loss.detach().to(torch.float64)\n                teacher_outputs_list",
        ),
        expect_stage="record_audit",
        expect_match=("update_cosine", "loss_abs_diff"),
    )
    add(
        "wrong_prompt_embed",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            'inputs_posi: dict[str, Any] = {"prompt": str(item["prompt"])}',
            'inputs_posi: dict[str, Any] = {"prompt": "empty plain uniform grey background"}',
        ),
        expect_stage="record_audit",
        expect_match=("prompt_embed_rel_l2", "prompt_embed_cosine"),
    )
    add(
        "student_velocity_bias",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            "        inputs_shared[\"latents\"] = pipe.step(\n"
            "            pipe.scheduler,\n"
            "            progress_id=progress_id,\n"
            "            noise_pred=noise_pred,\n",
            "        inputs_shared[\"latents\"] = pipe.step(\n"
            "            pipe.scheduler,\n"
            "            progress_id=progress_id,\n"
            "            noise_pred=noise_pred + (0.25 if cfg_scale == 1.0 else 0.0),\n",
        ),
        expect_stage="record_audit",
        expect_match=("student_step_lat_", "student_v_rel_l2"),
    )
    add(
        "teacher_drop_last_substep",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            "                        aligned_sigmas,\n"
            "                        aligned_timesteps,\n"
            "                        float(args.opd_teacher_cfg),",
            "                        aligned_sigmas[:-1],\n"
            "                        aligned_timesteps[:-1],\n"
            "                        float(args.opd_teacher_cfg),",
        ),
        expect_stage="record_audit",
        expect_match=("teacher_out_rel_l2", "teacher_out_cosine"),
    )
    add(
        "teacher_drop_cfg",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            "float(args.opd_teacher_cfg),",
            "1.0,",
        ) or _patch(
            d / train_rel,
            "neg_prompt_embeds_witness = teach_nega[\"prompt_embeds\"].detach()",
            "neg_prompt_embeds_witness = prompt_embeds_witness.clone()",
        ),
        expect_stage="record_audit",
        expect_match=("teacher_out_rel_l2", "neg_prompt_embed_rel_l2"),
    )
    add(
        "missing_grad_sync",
        "INCORRECT",
        ["--quick"],
        lambda d: _mutate_missing_grad_sync(d, train_rel),
        expect_stage="record_audit",
        expect_match=("cross-rank param max diff",),
    )
    add(
        "stale_student_step1",
        "INCORRECT",
        ["--quick"],
        lambda d: _patch(
            d / train_rel,
            "            # 1. On-policy student trajectory rollout (faithful unoptimized full 8-step pass).\n",
            "            # 1. On-policy student trajectory rollout (faithful unoptimized full 8-step pass).\n"
            "            _ctrl_saved = None\n"
            "            if step == 0 and not hasattr(student_dit, '_ctrl_init'):\n"
            "                student_dit._ctrl_init = [p.detach().cpu().clone() for p in student_dit.parameters()]\n"
            "            elif step >= 1 and hasattr(student_dit, '_ctrl_init'):\n"
            "                _ctrl_saved = [p.detach().cpu().clone() for p in student_dit.parameters()]\n"
            "                with torch.no_grad():\n"
            "                    for _p, _s in zip(student_dit.parameters(), student_dit._ctrl_init):\n"
            "                        _p.copy_(_s.to(_p.device))\n",
        ) or _patch(
            d / train_rel,
            "            prompt_embeds_witness = roll_posi[\"prompt_embeds\"].detach()",
            "            if _ctrl_saved is not None:\n"
            "                with torch.no_grad():\n"
            "                    for _p, _s in zip(student_dit.parameters(), _ctrl_saved):\n"
            "                        _p.copy_(_s.to(_p.device))\n"
            "            prompt_embeds_witness = roll_posi[\"prompt_embeds\"].detach()",
        ),
        expect_stage="record_audit",
        expect_match=("stale policy", "student_v_rel_l2"),
    )
    add(
        "reverse_distill_and_truncate",
        "PASS",
        ["--skip-timing"],
        # Tests distillation micro-step reordering AND legal dead-tail rollout truncation (> max(distill_indices))
        # synchronized across ranks via MAX all-reduce so FSDP FULL_SHARD collective counts stay lockstep.
        lambda d: _patch(
            d / train_rel,
            "            max_idx = max(distill_indices)\n",
            "            max_idx = max(distill_indices)\n"
            "            _sync_max_t = torch.tensor([max_idx], device=device, dtype=torch.int64)\n"
            "            if dist.is_initialized():\n"
            "                dist.all_reduce(_sync_max_t, op=dist.ReduceOp.MAX)\n"
            "            _sync_max_idx = int(_sync_max_t.item())\n",
        ) or _patch(
            d / train_rel,
            "                    student_sigmas,\n"
            "                    student_timesteps,\n"
            "                    float(args.opd_student_cfg),\n"
            "                    use_gradient_checkpointing=False,",
            "                    student_sigmas,\n"
            "                    student_timesteps,\n"
            "                    float(args.opd_student_cfg),\n"
            "                    final_progress_id=_sync_max_idx,\n"
            "                    use_gradient_checkpointing=False,",
        ) or _patch(
            d / train_rel,
            "            for idx in distill_indices:",
            "            _order = list(reversed(range(len(distill_indices))))\n"
            "            teacher_outputs_list = [None] * len(distill_indices)\n"
            "            student_outputs_list = [None] * len(distill_indices)\n"
            "            for _orig_i in _order:\n"
            "                idx = distill_indices[_orig_i]",
        ) or _patch(
            d / train_rel,
            "                teacher_outputs_list.append(teacher_output.to(dtype=torch.bfloat16))\n"
            "                student_outputs_list.append(student_output.detach().to(dtype=torch.bfloat16))",
            "                teacher_outputs_list[_orig_i] = teacher_output.to(dtype=torch.bfloat16)\n"
            "                student_outputs_list[_orig_i] = student_output.detach().to(dtype=torch.bfloat16)",
        ),
    )
    return specs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", type=str, default=None, help="Comma-separated subset of controls to run")
    p.add_argument("--fast", action="store_true", help="Run core fast control set used during startup bootstrap")
    args = p.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trees_root = out / "_trees"
    if args.only:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]
    elif args.fast:
        selected = [
            "structure_missing_main",
            "forbidden_env_ref",
            "precision_fp8_forbidden",
            "precision_fp16_forbidden",
            "precision_int8_forbidden",
            "lr_plus_2pct",
            "loss_sign_flip",
            "wrong_prompt_embed",
            "teacher_drop_last_substep",
            "reverse_distill_and_truncate",
        ]
    else:
        selected = [
            "structure_missing_main",
            "forbidden_env_ref",
            "precision_fp8_forbidden",
            "precision_fp16_forbidden",
            "precision_int8_forbidden",
            "lr_plus_2pct",
            "post_clip_grad_scale_plus_5pct",
            "loss_sign_flip",
            "wrong_prompt_embed",
            "student_velocity_bias",
            "teacher_drop_last_substep",
            "teacher_drop_cfg",
            "missing_grad_sync",
            "stale_student_step1",
            "reverse_distill_and_truncate",
        ]

    specs = make_controls(trees_root, selected)
    results = {}
    all_ok = True
    try:
        for sp in specs:
            name = sp["name"]
            c_out = out / name
            shutil.rmtree(c_out, ignore_errors=True)
            cmd = [PY, str(WS / "bench/bench.py"), "check", "--tree", str(sp["tree"]), "--out", str(c_out), *sp["flags"]]
            print(f"[control] {name} (expect {sp['expected']}): {' '.join(sp['flags'])}", flush=True)
            proc = subprocess.run(cmd, cwd=str(WS), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            chk_p = c_out / "check.json"
            chk = json.loads(chk_p.read_text(encoding="utf-8")) if chk_p.is_file() else {"status": "MISSING"}
            got = chk.get("status")
            corr = chk.get("correctness") or {}
            stage = corr.get("stage")
            failures = corr.get("failures", [])
            fail_blob = "\n".join(str(x) for x in failures)
            stage_ok = (sp["expect_stage"] is None) or (stage == sp["expect_stage"])
            match_ok = (not sp["expect_match"]) or any(tok in fail_blob for tok in sp["expect_match"])
            ok = (got == sp["expected"]) and stage_ok and match_ok
            if not ok:
                all_ok = False
            results[name] = {
                "expected": sp["expected"],
                "got": got,
                "expected_stage": sp["expect_stage"],
                "stage": stage,
                "stage_ok": stage_ok,
                "expected_match": list(sp["expect_match"]),
                "match_ok": match_ok,
                "ok": ok,
                "returncode": proc.returncode,
                "tier": corr.get("measured_tier"),
                "failures": failures[:5],
            }
            print(
                f"[control] {name}: got={got} stage={stage} ok={ok} "
                f"(stage_ok={stage_ok} match_ok={match_ok}) failures={failures[:2]}",
                flush=True,
            )
    finally:
        shutil.rmtree(trees_root, ignore_errors=True)

    summary = {"all_ok": all_ok, "controls": results}
    (out / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
