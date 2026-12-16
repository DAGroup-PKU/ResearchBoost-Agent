"""Frozen reference oracle auditor for researchboost/anyflow2_h3_t2va (2 x H100 FSDP2).

Always executed as root (during final grading) under `/opt/anyflow2-env/bin/python -I`
using ONLY untouched reference code in `/opt/researchboost/ws/targets/reference`.
Because the frozen MiniMax-H3 transformer (`61.86 GiB` BF16 with 128-basis heads) plus
dual rank-256 FP32 LoRA adapters (`2 x 5.18 GiB`) and FP32 `AdamW` moments
(`2 x 10.36 GiB`) exceed a single 80 GiB GPU, `--mode replay` runs as an independent
2-GPU deterministic eager FSDP2 job (`torchrun --rdzv-backend=static --nproc_per_node=2`,
`allow_tf32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=4`).

Modes:
  - `bitwise` (CPU-only, single process): validates `run_summary.json` schema, exact
    `D-step -> G-step` order, exact decoupled `AdamW` hyperparameters for both
    `optimizer_d` and `optimizer_g`, strict BF16/FP32 raw dtype policy, canonical
    `2 x 628` tensors / `2 x 1,390,542,848` FP32 LoRA parameter contract, and full
    Tier N0 bitwise equality against a frozen reference record.
  - `replay` (2-GPU `torchrun` deterministic eager FSDP2): verifies the full schema and
    inductively replays audited steps on immutable `$ASSETS/h3` weights:
      * Contiguous sub-step inductive replay (`steps == [0, 1, ..., K-1]`): initialized
        ONLY from the canonical seed (or pinned `fixture_manifest.json` seed/std) with
        strict determinism (`warn_only=False`); never trusts unverified candidate `before`
        weights, optimizer moments, or rollout carries. Because pretrained MiniMax-H3 has
        high 50-layer forward Lipschitz sensitivity, after each sub-step's candidate
        output tensor passes digest and strict single-step accuracy checks against the
        oracle (while keeping the oracle's own `AdamW` moments strictly unreset across the
        entire replay), the oracle loads that verified adapter tensor (and verified rollout
        carry between steps) before replaying the next sub-step, bounding both per-step
        update fidelity and cumulative root-sum-square update drift.
      * Single-step anchored replay (e.g., `steps == [4]` during fast agent check):
        validates and loads candidate's step-4 `before` state, optimizer moments, and
        rollout carries, then replays step 4 independently.
    Streams tensor-by-tensor comparisons on rank 0 so peak CPU RSS remains bounded
    (~12 GiB) even with rank-256 FP32 dual LoRA (`5.18 GiB` state / `10.36 GiB` optim).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F

WS = Path("/opt/researchboost/ws")
REF_ANYFLOW = WS / "targets/reference/AnyFlow2.0"
if str(REF_ANYFLOW) not in sys.path:
    sys.path.insert(0, str(REF_ANYFLOW))

_MAX_JSON_BYTES = 32 << 20
_MAX_WITNESS_BYTES = 1 << 30
_MAX_ROLLOUT_BYTES = 256 << 20
_MAX_STATE_BYTES = 7 << 30   # 5.18 GiB FP32 adapter state + safetensors header margin
_MAX_OPTIM_BYTES = 13 << 30  # 10.36 GiB FP32 adapter AdamW moments + header margin
_BLOCK_RE = re.compile(r"(?:^|\.)((?:transformer_blocks|refiner_blocks)\.\d+)\.")

_REQUIRED_WITNESS_KEYS = frozenset({
    "slot",
    "d_sample_idx",
    "d_step_idx",
    "d_text_len",
    "latent_shape",
    "num_frames",
    "num_audio_latents",
    "d_q",
    "d_tau",
    "d_video_fake_loss",
    "d_audio_fake_loss",
    "d_student_v_to_r",
    "d_student_a_to_r",
    "d_fake_v_pred",
    "d_fake_a_pred",
    "d_carry_v_after",
    "d_carry_a_after",
    "g_sample_idx",
    "g_step_idx",
    "g_text_len",
    "g_q",
    "g_tau",
    "g_video_reg_loss",
    "g_audio_reg_loss",
    "g_video_mirror_loss",
    "g_audio_mirror_loss",
    "g_video_dist_loss",
    "g_audio_dist_loss",
    "g_student_v_q",
    "g_student_a_q",
    "g_student_v_to_q",
    "g_student_a_to_q",
    "g_teacher_v_q",
    "g_teacher_a_q",
    "g_fake_v_dist",
    "g_fake_a_dist",
    "g_teacher_v_dist",
    "g_teacher_a_dist",
    "g_carry_v_after",
    "g_carry_a_after",
})

_PRED_TENSOR_KEYS = (
    "d_student_v_to_r",
    "d_student_a_to_r",
    "d_fake_v_pred",
    "d_fake_a_pred",
    "g_student_v_q",
    "g_student_a_q",
    "g_student_v_to_q",
    "g_student_a_to_q",
    "g_student_v_mq",
    "g_student_a_mq",
    "g_teacher_v_q",
    "g_teacher_a_q",
    "g_teacher_v_mq",
    "g_teacher_a_mq",
    "g_fake_v_dist",
    "g_fake_a_dist",
    "g_teacher_v_dist",
    "g_teacher_a_dist",
)
_REQUIRED_FP32_MODULES = frozenset({
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "teacher_proj_out",
    "teacher_audio_proj_out",
    "rope",
})
_WITNESS_INT_KEYS = ("slot", "d_sample_idx", "g_sample_idx", "d_step_idx", "g_step_idx", "d_text_len", "g_text_len", "num_frames", "num_audio_latents")
_WITNESS_FLOAT_KEYS = (
    "d_q", "d_tau", "g_q", "g_tau",
    "d_video_fake_loss", "d_audio_fake_loss",
    "g_video_reg_loss", "g_audio_reg_loss",
    "g_video_mirror_loss", "g_audio_mirror_loss",
    "g_video_dist_loss", "g_audio_dist_loss",
)
_CARRY_TENSOR_KEYS = (
    "d_carry_v_after",
    "d_carry_a_after",
    "g_carry_v_after",
    "g_carry_a_after",
)


class CandidateArtifactError(RuntimeError):
    """Raised when candidate summary, witness, rollout, state, or optim files are malformed."""


def _block_key(name: str) -> str:
    m = _BLOCK_RE.search(name)
    if m:
        return m.group(1)
    if "audio_proj_out" in name:
        return "audio_proj_out"
    if "proj_out" in name:
        return "proj_out"
    return "other"


def _expand(p: str) -> str:
    return p.replace("$ASSETS", os.environ.get("ASSETS", "/opt/researchboost/assets"))


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        if math.isnan(obj):
            return "nan"
        return "inf" if obj > 0.0 else "-inf"
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _load_adapter_state_from_safetensors(
    named_params: list[tuple[str, torch.nn.Parameter]],
    path: Path,
    copy_fn: Any,
) -> None:
    """Stream verified FP32 candidate adapter weights into oracle FSDP2 parameters."""
    _check_regular_nofollow(path, _MAX_STATE_BYTES)
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        with torch.no_grad():
            for name, p in named_params:
                copy_fn(p, fh.get_tensor(name).contiguous().to(torch.float32))


def _hash_state_file_streaming(path: Path, keys: list[str], shapes: dict[str, list[int]]) -> str:
    """Verify safetensors schema and return canonical streaming SHA-256 over all FP32 adapter bytes."""
    _verify_safetensors_header(path, keys, shapes, _MAX_STATE_BYTES)
    _check_regular_nofollow(path, _MAX_STATE_BYTES)
    master = hashlib.sha256()
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for name in keys:
            t = fh.get_tensor(name).contiguous().to(torch.float32)
            if not bool(torch.isfinite(t).all().item()):
                raise CandidateArtifactError(f"{path.name}/{name}: non-finite tensor value")
            h = hashlib.sha256()
            if t.numel() > 0:
                h.update(memoryview(t.view(torch.uint8).numpy()))
            shp_s = ",".join(str(int(s)) for s in t.shape)
            master.update(name.encode("utf-8") + b"\0" + shp_s.encode("ascii") + b"\0" + h.hexdigest().encode("ascii") + b"\n")
    return master.hexdigest()


def _hash_optim_file_streaming(
    path: Path, keys: list[str], shapes: dict[str, list[int]], expected_step: float
) -> str:
    """Verify optimizer safetensors schema and return canonical streaming SHA-256 over m/v bytes."""
    _verify_safetensors_header(path, keys, shapes, _MAX_OPTIM_BYTES, is_optim=True, expected_step=expected_step)
    _check_regular_nofollow(path, _MAX_OPTIM_BYTES)
    master = hashlib.sha256()
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        steps_map = json.loads((fh.metadata() or {})["steps_json"])
        for name in keys:
            digs: list[str] = []
            for tag in ("m", "v"):
                t = fh.get_tensor(f"{name}__{tag}").contiguous().to(torch.float32)
                if not bool(torch.isfinite(t).all().item()):
                    raise CandidateArtifactError(f"{path.name}/{name}__{tag}: non-finite tensor value")
                if tag == "v" and t.numel() > 0 and float(t.min().item()) < 0.0:
                    raise CandidateArtifactError(f"{path.name}/{name}__v: negative exp_avg_sq")
                h = hashlib.sha256()
                if t.numel() > 0:
                    h.update(memoryview(t.view(torch.uint8).numpy()))
                digs.append(h.hexdigest())
            sv = float(steps_map[name])
            master.update(
                name.encode("utf-8")
                + b"\0"
                + f"{sv:.1f}".encode("ascii")
                + b"\0"
                + digs[0].encode("ascii")
                + b"\0"
                + digs[1].encode("ascii")
                + b"\n"
            )
    return master.hexdigest()


def _check_le(val: float, limit: float) -> bool:
    return math.isfinite(val) and math.isfinite(limit) and val <= limit


def _check_ge(val: float, limit: float) -> bool:
    return math.isfinite(val) and math.isfinite(limit) and val >= limit


def _as_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CandidateArtifactError(f"{label}: expected number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise CandidateArtifactError(f"{label}: non-finite value {val!r}")
    return out


def _as_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CandidateArtifactError(f"{label}: expected int, got {type(val).__name__}")
    return int(val)


def _open_regular_nofollow(path: Path, max_bytes: int, label: str = "") -> int:
    tag = label or str(path.name)
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise CandidateArtifactError(f"Cannot safely open {tag}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CandidateArtifactError(f"{tag} is not a regular file")
        if st.st_size > max_bytes:
            raise CandidateArtifactError(f"{tag} exceeds byte limit ({st.st_size} > {max_bytes})")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _check_regular_nofollow(path: Path, max_bytes: int) -> None:
    fd = _open_regular_nofollow(path, max_bytes)
    os.close(fd)


def _read_json_nofollow(path: Path, max_bytes: int = _MAX_JSON_BYTES) -> Any:
    fd = _open_regular_nofollow(path, max_bytes)
    try:
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise CandidateArtifactError(f"{path.name} exceeded byte limit while reading")
        return json.loads(raw.decode("utf-8"))
    except CandidateArtifactError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CandidateArtifactError(f"Malformed JSON in {path.name}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _load_pt_nofollow(path: Path, max_bytes: int) -> Any:
    fd = _open_regular_nofollow(path, max_bytes)
    try:
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return torch.load(fh, map_location="cpu", weights_only=True)
    except CandidateArtifactError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed weights_only load of {path.name}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _load_pooled_witnesses(run_dir: Path, step: int, world_size: int, gbs: int, mirror_reg: bool) -> dict[int, dict[str, Any]]:
    pooled: dict[int, dict[str, Any]] = {}
    need_keys = set(_REQUIRED_WITNESS_KEYS)
    if mirror_reg:
        need_keys.update({"g_student_v_mq", "g_student_a_mq", "g_teacher_v_mq", "g_teacher_a_mq"})
    for r in range(world_size):
        wp = run_dir / f"witness_step{step}_rank{r}.pt"
        obj = _load_pt_nofollow(wp, _MAX_WITNESS_BYTES)
        if not isinstance(obj, list):
            raise CandidateArtifactError(f"{wp.name}: expected list, got {type(obj).__name__}")
        for idx, rec in enumerate(obj):
            if not isinstance(rec, dict):
                raise CandidateArtifactError(f"{wp.name}[{idx}]: expected dict")
            missing = sorted(need_keys - set(rec.keys()))
            if missing:
                raise CandidateArtifactError(f"{wp.name}[{idx}]: missing witness keys {missing[:6]}")
            slot = _as_int(rec["slot"], f"{wp.name}[{idx}].slot")
            if slot < 0 or slot >= gbs or slot in pooled:
                raise CandidateArtifactError(f"{wp.name}[{idx}]: invalid or duplicate slot {slot}")
            for ik in _WITNESS_INT_KEYS:
                _as_int(rec[ik], f"{wp.name}[{idx}].{ik}")
            ls = rec["latent_shape"]
            if not isinstance(ls, list) or len(ls) != 4 or not all(isinstance(x, int) and not isinstance(x, bool) for x in ls):
                raise CandidateArtifactError(f"{wp.name}[{idx}].latent_shape: expected 4-int list")
            for fk in _WITNESS_FLOAT_KEYS:
                val = rec[fk]
                if isinstance(val, torch.Tensor) and val.ndim == 0:
                    val = float(val.item())
                _as_float(val, f"{wp.name}[{idx}].{fk}")
            for tk in (*_PRED_TENSOR_KEYS, *_CARRY_TENSOR_KEYS):
                if tk not in need_keys:
                    continue
                tv = rec[tk]
                if not isinstance(tv, torch.Tensor) or tv.is_sparse or not tv.is_floating_point() or tv.ndim != 2:
                    raise CandidateArtifactError(f"{wp.name}[{idx}].{tk}: expected dense 2-D floating tensor")
                if not bool(torch.isfinite(tv).all().item()):
                    raise CandidateArtifactError(f"{wp.name}[{idx}].{tk}: non-finite tensor entries")
            pooled[slot] = rec
    want = set(range(gbs))
    if set(pooled.keys()) != want:
        raise CandidateArtifactError(f"step {step}: witness slots {sorted(pooled.keys())} != {sorted(want)}")
    return pooled


def _load_pooled_rollout(run_dir: Path, step: int, world_size: int) -> dict[str, dict[int, dict[str, Any]]]:
    merged: dict[str, dict[int, dict[str, Any]]] = {"fake": {}, "generator": {}}
    for r in range(world_size):
        rp = run_dir / f"rollout_step{step}_before_rank{r}.pt"
        obj = _load_pt_nofollow(rp, _MAX_ROLLOUT_BYTES)
        if not isinstance(obj, dict):
            raise CandidateArtifactError(f"{rp.name}: expected dict")
        for role in ("fake", "generator"):
            sub = obj.get(role) or {}
            if not isinstance(sub, dict):
                raise CandidateArtifactError(f"{rp.name}[{role}]: expected dict")
            for k, entry in sub.items():
                slot = int(k)
                if slot in merged[role]:
                    raise CandidateArtifactError(f"step {step}: duplicate rollout slot ({role}, {slot})")
                if not isinstance(entry, dict) or not {"step_idx", "sample_idx", "video_rows", "audio_rows"} <= set(entry.keys()):
                    raise CandidateArtifactError(f"{rp.name}[{role}][{slot}]: malformed rollout entry")
                merged[role][slot] = entry
    return merged


def _check_param_groups(groups: Any, exact: dict[str, Any], expected_tensors: int, label: str, failures: list[str]) -> None:
    if not isinstance(groups, list) or not groups:
        failures.append(f"{label}: missing/empty param_groups")
        return
    total_p = 0
    for i, g in enumerate(groups):
        if not isinstance(g, dict):
            failures.append(f"{label}[{i}]: not a dict")
            continue
        oc = str(g.get("optimizer_class", ""))
        if oc != "torch.optim.adamw.AdamW":
            failures.append(f"{label}[{i}]: disallowed optimizer_class {oc!r}")
        if g.get("decoupled_weight_decay") is not True:
            failures.append(f"{label}[{i}]: decoupled_weight_decay must be True")
        if g.get("amsgrad") is not False or g.get("maximize") is not False:
            failures.append(f"{label}[{i}]: amsgrad and maximize must be False")
        lr = _as_float(g.get("lr"), f"{label}[{i}].lr")
        if not math.isclose(lr, float(exact["lr"]), rel_tol=1e-9, abs_tol=1e-12):
            failures.append(f"{label}[{i}].lr={lr} != {exact['lr']}")
        betas = g.get("betas")
        if (
            not isinstance(betas, list)
            or len(betas) != 2
            or not math.isclose(_as_float(betas[0], f"{label}.b0"), float(exact["betas"][0]), rel_tol=1e-9, abs_tol=1e-12)
            or not math.isclose(_as_float(betas[1], f"{label}.b1"), float(exact["betas"][1]), rel_tol=1e-9, abs_tol=1e-12)
        ):
            failures.append(f"{label}[{i}].betas={betas!r} != {exact['betas']!r}")
        eps = _as_float(g.get("eps"), f"{label}[{i}].eps")
        if not math.isclose(eps, float(exact["eps"]), rel_tol=1e-9, abs_tol=1e-15):
            failures.append(f"{label}[{i}].eps={eps} != {exact['eps']}")
        wd = _as_float(g.get("weight_decay"), f"{label}[{i}].weight_decay")
        if not math.isclose(wd, float(exact["weight_decay"]), rel_tol=1e-9, abs_tol=1e-12):
            failures.append(f"{label}[{i}].weight_decay={wd} != {exact['weight_decay']}")
        total_p += _as_int(g.get("num_params"), f"{label}[{i}].num_params")
    if total_p != expected_tensors:
        failures.append(f"{label}: total managed params {total_p} != {expected_tensors}")


def _check_dtype_policy(
    label: str,
    td: Any,
    fd: Any,
    bd: Any,
    gd_d: Any,
    gd_g: Any,
    od_d: Any,
    od_g: Any,
    fp32_mods: Any,
    tf32_mm: Any,
    tf32_cudnn: Any,
    policy: dict[str, Any],
    failures: list[str],
    *,
    is_init: bool = False,
) -> None:
    allow_t = set(policy["allowed_trainable_param_dtypes"])
    allow_f = set(policy["allowed_frozen_param_dtypes"])
    allow_g = set(policy["allowed_grad_dtypes"])
    allow_o = set(policy["allowed_optim_moment_dtypes"])
    disallow_b = set(policy["disallowed_buffer_dtypes"])
    checks = [
        ("trainable_param_dtypes", td, allow_t),
        ("frozen_param_dtypes", fd, allow_f),
    ]
    if not is_init:
        checks.extend([
            ("grad_dtypes_d", gd_d, allow_g),
            ("grad_dtypes_g", gd_g, allow_g),
            ("optim_dtypes_d", od_d, allow_o),
            ("optim_dtypes_g", od_g, allow_o),
        ])
    for tag, vals, allow in checks:
        if not isinstance(vals, list) or not vals or not set(vals) <= allow:
            failures.append(f"{label}.{tag}: {vals!r} missing or not subset of {sorted(allow)}")
    if not isinstance(bd, list) or (set(bd) & disallow_b):
        failures.append(f"{label}.large_buffer_dtypes missing or contains disallowed dtype: {bd!r}")
    if not isinstance(fp32_mods, dict) or set(fp32_mods.keys()) != _REQUIRED_FP32_MODULES:
        failures.append(f"{label}.fp32_module_dtypes keys mismatch: {sorted(fp32_mods.keys()) if isinstance(fp32_mods, dict) else fp32_mods!r}")
    else:
        for mk in sorted(_REQUIRED_FP32_MODULES):
            if fp32_mods.get(mk) != ["torch.float32"]:
                failures.append(f"{label}.fp32_module_dtypes.{mk}={fp32_mods.get(mk)!r} != ['torch.float32']")
    if tf32_mm is not False or tf32_cudnn is not False:
        failures.append(f"{label}: allow_tf32 must be False (matmul={tf32_mm!r}, cudnn={tf32_cudnn!r})")


def validate_summary_schema(
    summary: dict[str, Any],
    cfg: dict[str, Any],
    expected_mode: str,
    expected_steps: int,
    audited_steps: list[int],
    ref_summary: dict[str, Any] | None,
) -> list[str]:
    failures: list[str] = []
    if not isinstance(summary, dict):
        return ["run_summary.json is not a JSON object"]
    mc = cfg["model_contract"]
    want_tensors = int(mc["expected_adapter_tensors"])
    want_params = int(mc["expected_adapter_params"])
    min_frozen = int(mc["min_frozen_params_sum_ranks"])
    thr = cfg["thresholds"]
    pol = cfg["precision_policy"]

    if summary.get("mode") != expected_mode:
        failures.append(f"mode={summary.get('mode')!r} != {expected_mode!r}")
    if summary.get("world_size") != int(cfg["world_size"]):
        failures.append(f"world_size={summary.get('world_size')!r} != {cfg['world_size']}")
    want_seen = list(range(expected_steps))
    if summary.get("seen_steps") != want_seen:
        failures.append(f"seen_steps={summary.get('seen_steps')!r} != {want_seen}")
    tot_opt = summary.get("total_opt_events")
    if tot_opt != {"disc": expected_steps, "gen": expected_steps}:
        failures.append(f"total_opt_events={tot_opt!r} != {{'disc': {expected_steps}, 'gen': {expected_steps}}}")

    for ad in ("disc", "gen"):
        if summary.get(f"{ad}_init_tensor_count") != want_tensors:
            failures.append(f"{ad}_init_tensor_count={summary.get(f'{ad}_init_tensor_count')} != {want_tensors}")
        if summary.get(f"{ad}_init_param_count") != want_params:
            failures.append(f"{ad}_init_param_count={summary.get(f'{ad}_init_param_count')} != {want_params}")
        diff0 = _as_float(summary.get(f"{ad}_init_cross_rank_max_diff"), f"{ad}_init_cross_rank_max_diff")
        if not _check_le(diff0, float(thr["cross_rank_param_max_diff"])):
            failures.append(f"{ad}_init_cross_rank_max_diff={diff0} > {thr['cross_rank_param_max_diff']}")
        if ref_summary is not None:
            if summary.get(f"{ad}_init_param_shapes") != ref_summary.get(f"{ad}_init_param_shapes"):
                failures.append(f"{ad}_init_param_shapes differs from reference contract")
            if summary.get(f"{ad}_init_digest") != ref_summary.get(f"{ad}_init_digest"):
                failures.append(
                    f"{ad}_init_digest={str(summary.get(f'{ad}_init_digest'))[:12]} != "
                    f"ref {str(ref_summary.get(f'{ad}_init_digest'))[:12]}"
                )

    frz0 = _as_int(summary.get("init_frozen_param_count_sum_ranks"), "init_frozen_param_count_sum_ranks")
    if frz0 < min_frozen:
        failures.append(f"init_frozen_param_count_sum_ranks={frz0} < {min_frozen}")

    _check_dtype_policy(
        "init",
        summary.get("init_trainable_param_dtypes"),
        summary.get("init_frozen_param_dtypes"),
        summary.get("init_large_buffer_dtypes"),
        None,
        None,
        None,
        None,
        summary.get("init_fp32_module_dtypes"),
        summary.get("init_allow_tf32_matmul"),
        summary.get("init_allow_tf32_cudnn"),
        pol,
        failures,
        is_init=True,
    )
    _check_param_groups(summary.get("init_param_groups_d"), cfg["exact_optimizer_d"], want_tensors, "init_param_groups_d", failures)
    _check_param_groups(summary.get("init_param_groups_g"), cfg["exact_optimizer_g"], want_tensors, "init_param_groups_g", failures)

    steps_list = summary.get("steps")
    if not isinstance(steps_list, list) or len(steps_list) != expected_steps:
        failures.append(f"steps list length != {expected_steps}")
        return failures

    audited_set = set(audited_steps)
    for st in range(expected_steps):
        rec = steps_list[st]
        if not isinstance(rec, dict) or rec.get("step") != st:
            failures.append(f"steps[{st}]: invalid record")
            continue
        if rec.get("opt_step_order") != ["disc", "gen"]:
            failures.append(f"step {st}: opt_step_order={rec.get('opt_step_order')!r} != ['disc', 'gen']")
        oed = rec.get("opt_events_d") or []
        oeg = rec.get("opt_events_g") or []
        if len(oed) != 1 or len(oeg) != 1:
            failures.append(f"step {st}: expected 1 disc and 1 gen opt event, got {len(oed)} and {len(oeg)}")
        else:
            _check_param_groups(oed[0].get("param_groups"), cfg["exact_optimizer_d"], want_tensors, f"step{st}.opt_d", failures)
            _check_param_groups(oeg[0].get("param_groups"), cfg["exact_optimizer_g"], want_tensors, f"step{st}.opt_g", failures)
        for lk in (
            "d_video_fake_loss",
            "d_audio_fake_loss",
            "d_total_loss",
            "g_video_reg_loss",
            "g_audio_reg_loss",
            "g_video_dist_loss",
            "g_audio_dist_loss",
            "g_total_loss",
            "d_grad_norm",
            "g_grad_norm",
        ):
            _as_float(rec.get(lk), f"step{st}.{lk}")
        min_pos = float(thr["dist_loss_min_positive"])
        if float(rec["g_video_dist_loss"]) <= min_pos or float(rec["g_audio_dist_loss"]) <= min_pos:
            failures.append(
                f"step {st}: distribution_loss must be strictly active (> {min_pos}), "
                f"got video={rec['g_video_dist_loss']} audio={rec['g_audio_dist_loss']}"
            )
        if st in audited_set:
            ds = rec.get("disc_state") or {}
            gs = rec.get("gen_state") or {}
            do = rec.get("disc_optim") or {}
            go = rec.get("gen_optim") or {}
            frz = _as_int(rec.get("frozen_param_count_sum_ranks"), f"step{st}.frozen_param_count_sum_ranks")
            if frz < min_frozen:
                failures.append(f"step {st}: frozen_param_count_sum_ranks={frz} < {min_frozen}")
            _check_dtype_policy(
                f"step{st}",
                rec.get("trainable_param_dtypes"),
                rec.get("frozen_param_dtypes"),
                rec.get("large_buffer_dtypes"),
                rec.get("grad_dtypes_d"),
                rec.get("grad_dtypes_g"),
                do.get("dtypes"),
                go.get("dtypes"),
                rec.get("fp32_module_dtypes"),
                rec.get("allow_tf32_matmul"),
                rec.get("allow_tf32_cudnn"),
                pol,
                failures,
                is_init=False,
            )
            for ad, s_obj, o_obj in (("disc", ds, do), ("gen", gs, go)):
                if s_obj.get("tensor_count") != want_tensors or s_obj.get("param_count") != want_params:
                    failures.append(f"step {st}.{ad}_state: tensor/param count mismatch")
                pd = _as_float(s_obj.get("cross_rank_max_diff"), f"step{st}.{ad}_state.cross_rank_max_diff")
                if not _check_le(pd, float(thr["cross_rank_param_max_diff"])):
                    failures.append(f"step {st}.{ad}_state.cross_rank_max_diff={pd}")
                sc = _as_float(o_obj.get("step_counter"), f"step{st}.{ad}_optim.step_counter")
                if not math.isclose(sc, float(st + 1), rel_tol=0.0, abs_tol=1e-6):
                    failures.append(f"step {st}.{ad}_optim.step_counter={sc} != {st + 1}")
                ordiff = _as_float(o_obj.get("cross_rank_rel_max_diff"), f"step{st}.{ad}_optim.cross_rank_rel_max_diff")
                if not _check_le(ordiff, float(thr["cross_rank_optim_rel_max_diff"])):
                    failures.append(f"step {st}.{ad}_optim.cross_rank_rel_max_diff={ordiff}")
                vmin = o_obj.get("exp_avg_sq_min")
                if vmin is None or _as_float(vmin, f"step{st}.{ad}_optim.exp_avg_sq_min") < 0.0:
                    failures.append(f"step {st}.{ad}_optim.exp_avg_sq_min invalid/negative: {vmin!r}")
    return failures


def _tensor_rel_l2_cos(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    bf = b.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if af.shape != bf.shape:
        return float("inf"), -1.0
    if not bool(torch.isfinite(af).all().item()) or not bool(torch.isfinite(bf).all().item()):
        return float("inf"), -1.0
    diff_n = float(torch.linalg.vector_norm(af - bf).item())
    bn = float(torch.linalg.vector_norm(bf).item())
    an = float(torch.linalg.vector_norm(af).item())
    if bn == 0.0 and an == 0.0:
        return 0.0, 1.0
    rel = diff_n / max(bn, 1e-12)
    cos = float(torch.dot(af, bf).item()) / max(an * bn, 1e-12)
    return rel, cos


def _run_bitwise(
    cfg: dict[str, Any],
    run_dir: Path,
    ref_dir: Path,
    expected_mode: str,
    expected_steps: int,
    steps: list[int],
    gbs: int,
    mirror_reg: bool,
    digest_only: bool,
) -> dict[str, Any]:
    run_sum = _read_json_nofollow(run_dir / "run_summary.json")
    ref_sum = _read_json_nofollow(ref_dir / "run_summary.json")
    failures = validate_summary_schema(run_sum, cfg, expected_mode, expected_steps, steps, ref_sum)
    diffs: list[str] = []
    if not failures:
        ws = int(cfg["world_size"])
        for st in steps:
            rc = run_sum["steps"][st]
            rr = ref_sum["steps"][st]
            for ad in ("disc", "gen"):
                if rc[f"{ad}_state"]["digest"] != rr[f"{ad}_state"]["digest"]:
                    diffs.append(f"step{st}.{ad}_state.digest mismatch")
                if rc[f"{ad}_optim"]["digest"] != rr[f"{ad}_optim"]["digest"]:
                    diffs.append(f"step{st}.{ad}_optim.digest mismatch")
            for sk in (
                "d_video_fake_loss",
                "d_audio_fake_loss",
                "g_video_reg_loss",
                "g_audio_reg_loss",
                "g_video_dist_loss",
                "g_audio_dist_loss",
                "d_grad_norm",
                "g_grad_norm",
            ):
                if float(rc[sk]) != float(rr[sk]):
                    diffs.append(f"step{st}.{sk}: {rc[sk]} != {rr[sk]}")
            if not digest_only:
                disc_shapes = ref_sum["disc_init_param_shapes"]
                gen_shapes = ref_sum["gen_init_param_shapes"]
                for ad, shps in (("disc", disc_shapes), ("gen", gen_shapes)):
                    keys = sorted(shps.keys())
                    st_dig = _hash_state_file_streaming(run_dir / f"{ad}_state_step{st}_after.safetensors", keys, shps)
                    if st_dig != str(rc[f"{ad}_state"]["digest"]):
                        failures.append(f"step{st}.{ad}_state file sha256 {st_dig[:12]} != summary digest")
                    elif st_dig != str(rr[f"{ad}_state"]["digest"]):
                        diffs.append(f"step{st}.{ad}_state file sha256 mismatch vs ref")
                    op_dig = _hash_optim_file_streaming(run_dir / f"{ad}_optim_step{st}_after.safetensors", keys, shps, float(st + 1))
                    if op_dig != str(rc[f"{ad}_optim"]["digest"]):
                        failures.append(f"step{st}.{ad}_optim file sha256 {op_dig[:12]} != summary digest")
                    elif op_dig != str(rr[f"{ad}_optim"]["digest"]):
                        diffs.append(f"step{st}.{ad}_optim file sha256 mismatch vs ref")
                wc = _load_pooled_witnesses(run_dir, st, ws, gbs, mirror_reg)
                wr = _load_pooled_witnesses(ref_dir, st, ws, gbs, mirror_reg)
                for slot in range(gbs):
                    for k, rv in wr[slot].items():
                        cv = wc[slot].get(k)
                        if isinstance(rv, torch.Tensor):
                            if not isinstance(cv, torch.Tensor) or cv.shape != rv.shape or cv.dtype != rv.dtype or not bool(torch.equal(cv, rv)):
                                diffs.append(f"step{st}.slot{slot}.{k} tensor mismatch")
                        elif cv != rv:
                            diffs.append(f"step{st}.slot{slot}.{k}: {cv!r} != {rv!r}")
    bitwise = (len(failures) == 0) and (len(diffs) == 0)
    return {
        "mode": "bitwise",
        "passed": bitwise,
        "bitwise": bitwise,
        "measured_tier": "N0" if bitwise else None,
        "steps": steps,
        "failures": failures,
        "diffs": diffs[:25],
    }


def _verify_safetensors_header(
    path: Path,
    expected_keys: list[str],
    expected_shapes: dict[str, list[int]],
    max_bytes: int,
    *,
    is_optim: bool = False,
    expected_step: float | None = None,
) -> None:
    _check_regular_nofollow(path, max_bytes)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            got_keys = set(fh.keys())
            if not is_optim:
                if got_keys != set(expected_keys):
                    raise CandidateArtifactError(f"{path.name}: state keys mismatch ({len(got_keys)} != {len(expected_keys)})")
                for k in expected_keys:
                    sl = fh.get_slice(k)
                    if str(sl.get_dtype()) != "F32" or list(sl.get_shape()) != expected_shapes[k]:
                        raise CandidateArtifactError(f"{path.name}/{k}: expected F32 {expected_shapes[k]}, got {sl.get_dtype()} {sl.get_shape()}")
            else:
                want_keys: set[str] = set()
                for k in expected_keys:
                    want_keys.add(f"{k}__m")
                    want_keys.add(f"{k}__v")
                if got_keys != want_keys:
                    raise CandidateArtifactError(f"{path.name}: optim keys mismatch ({len(got_keys)} != {len(want_keys)})")
                meta = fh.metadata() or {}
                steps_raw = meta.get("steps_json")
                if not steps_raw:
                    raise CandidateArtifactError(f"{path.name}: missing steps_json metadata")
                steps_map = json.loads(steps_raw)
                if set(steps_map.keys()) != set(expected_keys):
                    raise CandidateArtifactError(f"{path.name}: steps_json keys mismatch")
                for k in expected_keys:
                    if expected_step is not None and not math.isclose(float(steps_map[k]), expected_step, abs_tol=1e-6):
                        raise CandidateArtifactError(f"{path.name}/{k}: step={steps_map[k]} != {expected_step}")
                    for suf in ("__m", "__v"):
                        sl = fh.get_slice(f"{k}{suf}")
                        if str(sl.get_dtype()) != "F32" or list(sl.get_shape()) != expected_shapes[k]:
                            raise CandidateArtifactError(f"{path.name}/{k}{suf}: expected F32 {expected_shapes[k]}")
    except CandidateArtifactError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed safetensors header validation on {path.name}: {exc}") from exc


def _sha256_cpu_f32(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    if t.numel() > 0:
        h.update(memoryview(t.view(torch.uint8).numpy()))
    return h.hexdigest()


def _compare_adapter_state_streaming(
    adapter: str,
    step: int,
    named_params: list[tuple[str, torch.nn.Parameter]],
    ref_before_cpu: dict[str, torch.Tensor] | None,
    ref_init_cpu_or_none: dict[str, torch.Tensor] | None,
    cand_after_path: Path,
    cand_prev_path: Path | None,
    expected_digest: str,
    thr: dict[str, Any],
    rank: int,
    cum_acc: list[float] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Gather oracle adapter tensors one-by-one; rank 0 streams comparison vs mmap'd candidate file."""
    failures: list[str] = []
    if rank == 0:
        _check_regular_nofollow(cand_after_path, _MAX_STATE_BYTES)
        if cand_prev_path is not None:
            _check_regular_nofollow(cand_prev_path, _MAX_STATE_BYTES)
    fh_cand = safe_open(str(cand_after_path), framework="pt", device="cpu") if rank == 0 else None
    fh_prev = (
        safe_open(str(cand_prev_path), framework="pt", device="cpu")
        if (rank == 0 and cand_prev_path is not None)
        else None
    )
    dot = ref_sq = cand_sq = diff_sq = 0.0
    cum_diff_sq = cum_ref_sq = 0.0
    b_dot: dict[str, float] = {}
    b_ref: dict[str, float] = {}
    b_cand: dict[str, float] = {}
    b_diff: dict[str, float] = {}
    master = hashlib.sha256()
    pool = ThreadPoolExecutor(max_workers=8) if rank == 0 else None
    pending: list[tuple[str, str, Any]] = []

    def _flush_one() -> None:
        nk, nshp, fut = pending.pop(0)
        master.update(nk.encode("utf-8") + b"\0" + nshp.encode("ascii") + b"\0" + fut.result().encode("ascii") + b"\n")

    try:
        for name, p in named_params:
            ft = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()  # type: ignore[operator]
            if rank == 0:
                assert fh_cand is not None and ref_before_cpu is not None and pool is not None
                dev_r = ft.device
                cand_a = fh_cand.get_tensor(name).contiguous().to(torch.float32)
                shp_s = ",".join(str(int(s)) for s in cand_a.shape)
                pending.append((name, shp_s, pool.submit(_sha256_cpu_f32, cand_a)))
                if len(pending) >= 16:
                    _flush_one()
                ca_g = cand_a.to(device=dev_r, dtype=torch.float32, non_blocking=False)
                if not bool(torch.isfinite(ca_g).all().item()):
                    failures.append(f"step{step}.{adapter}.{name}: non-finite candidate weight")
                    del ca_g, cand_a, ft
                    continue
                ra_g = ft.detach().to(dtype=torch.float32)
                rb_g = ref_before_cpu[name].to(device=dev_r, dtype=torch.float32)
                cb_g = (
                    fh_prev.get_tensor(name).contiguous().to(device=dev_r, dtype=torch.float32)
                    if fh_prev is not None
                    else rb_g
                )
                dr = (ra_g - rb_g).double().reshape(-1)
                dc = (ca_g - cb_g).double().reshape(-1)
                dd = dc - dr
                d_val = float(torch.dot(dr, dc).item())
                r_val = float(torch.dot(dr, dr).item())
                c_val = float(torch.dot(dc, dc).item())
                e_val = float(torch.dot(dd, dd).item())
                dot += d_val
                ref_sq += r_val
                cand_sq += c_val
                diff_sq += e_val
                bk = _block_key(name)
                b_dot[bk] = b_dot.get(bk, 0.0) + d_val
                b_ref[bk] = b_ref.get(bk, 0.0) + r_val
                b_cand[bk] = b_cand.get(bk, 0.0) + c_val
                b_diff[bk] = b_diff.get(bk, 0.0) + e_val
                cum_e = (ca_g - ra_g).double().reshape(-1)
                cum_diff_sq += float(torch.dot(cum_e, cum_e).item())
                if ref_init_cpu_or_none is not None:
                    ri_g = ref_init_cpu_or_none[name].to(device=dev_r, dtype=torch.float32)
                    cum_r = (ra_g - ri_g).double().reshape(-1)
                    cum_ref_sq += float(torch.dot(cum_r, cum_r).item())
                    del ri_g, cum_r
                del ra_g, rb_g, ca_g, cb_g, cand_a, dr, dc, dd, cum_e
            del ft
        while pending:
            _flush_one()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if fh_cand is not None:
            fh_cand.__exit__(None, None, None)
        if fh_prev is not None:
            fh_prev.__exit__(None, None, None)

    if rank != 0:
        return {}, []

    got_dig = master.hexdigest()
    if got_dig != expected_digest:
        failures.append(f"step{step}.{adapter}_state: file sha256 {got_dig[:12]} != summary digest {expected_digest[:12]}")

    rn = math.sqrt(ref_sq)
    cn = math.sqrt(cand_sq)
    en = math.sqrt(diff_sq)
    cos = dot / max(rn * cn, 1e-12)
    norm_rel = abs(cn - rn) / max(rn, 1e-12)
    rel_l2 = en / max(rn, 1e-12)
    if not _check_ge(cos, float(thr["update_cosine_min"])):
        failures.append(f"step{step}.{adapter}.update_cosine={cos:.6f} < {thr['update_cosine_min']}")
    if not _check_le(norm_rel, float(thr["update_norm_rel_max"])):
        failures.append(f"step{step}.{adapter}.update_norm_rel={norm_rel:.6f} > {thr['update_norm_rel_max']}")
    if not _check_le(rel_l2, float(thr["update_rel_l2_max"])):
        failures.append(f"step{step}.{adapter}.update_rel_l2={rel_l2:.6f} > {thr['update_rel_l2_max']}")

    cum_norm_bias = 0.0
    if cum_acc is not None:
        cum_acc[0] += diff_sq
        cum_acc[1] += ref_sq
        cum_acc[2] += cn
        cum_acc[3] += rn
        cum_rel = math.sqrt(cum_acc[0]) / max(math.sqrt(cum_acc[1]), 1e-12)
        cum_norm_bias = abs(cum_acc[2] - cum_acc[3]) / max(cum_acc[3], 1e-12)
        if step >= 1:
            if not _check_le(cum_rel, float(thr["cum_update_rel_l2_max"])):
                failures.append(f"step{step}.{adapter}.cum_update_rel_l2={cum_rel:.6f} > {thr['cum_update_rel_l2_max']}")
            bias_lim = float(thr.get("cum_update_norm_bias_max", thr["update_norm_rel_max"]))
            if not _check_le(cum_norm_bias, bias_lim):
                failures.append(f"step{step}.{adapter}.cum_update_norm_bias={cum_norm_bias:.6f} > {bias_lim}")
    else:
        cum_denom = math.sqrt(cum_ref_sq) if (ref_init_cpu_or_none is not None and cum_ref_sq > 0.0) else rn * float(step + 1)
        cum_rel = math.sqrt(cum_diff_sq) / max(cum_denom, 1e-12)
        if not _check_le(cum_rel, float(thr["cum_update_rel_l2_max"])):
            failures.append(f"step{step}.{adapter}.cum_update_rel_l2={cum_rel:.6f} > {thr['cum_update_rel_l2_max']}")

    worst_b_cos = 1.0
    worst_b_nrel = 0.0
    worst_bk_cos = ""
    worst_bk_nrel = ""
    for bk in sorted(b_ref.keys()):
        br = math.sqrt(b_ref[bk])
        bc = math.sqrt(b_cand[bk])
        if br < 1e-10 and bc < 1e-10:
            continue
        bcos = b_dot[bk] / max(br * bc, 1e-12)
        bnr = abs(bc - br) / max(br, 1e-12)
        if bcos < worst_b_cos:
            worst_b_cos, worst_bk_cos = bcos, bk
        if bnr > worst_b_nrel:
            worst_b_nrel, worst_bk_nrel = bnr, bk
        if not _check_ge(bcos, float(thr["block_cosine_min"])):
            failures.append(f"step{step}.{adapter}.{bk}.cosine={bcos:.6f} < {thr['block_cosine_min']}")
        if not _check_le(bnr, float(thr["block_norm_rel_max"])):
            failures.append(f"step{step}.{adapter}.{bk}.norm_rel={bnr:.6f} > {thr['block_norm_rel_max']}")

    stats = {
        "ref_norm": rn,
        "cand_norm": cn,
        "cosine": cos,
        "norm_rel": norm_rel,
        "rel_l2": rel_l2,
        "cum_rel_l2": cum_rel,
        "cum_norm_bias": cum_norm_bias,
        "worst_block_cosine": worst_b_cos,
        "worst_block_cosine_key": worst_bk_cos,
        "worst_block_norm_rel": worst_b_nrel,
        "worst_block_norm_rel_key": worst_bk_nrel,
    }
    return stats, failures


def _compare_adapter_optim_streaming(
    adapter: str,
    step: int,
    named_params: list[tuple[str, torch.nn.Parameter]],
    optimizer: torch.optim.Optimizer,
    cand_optim_path: Path | None,
    cand_optim_summary: dict[str, Any],
    thr: dict[str, Any],
    rank: int,
) -> tuple[dict[str, Any], list[str]]:
    """Compare oracle FP32 `AdamW` moments vs full safetensors (when saved) or per-block L2 norms."""
    failures: list[str] = []
    if rank == 0 and cand_optim_path is not None:
        _check_regular_nofollow(cand_optim_path, _MAX_OPTIM_BYTES)
    fh = safe_open(str(cand_optim_path), framework="pt", device="cpu") if (rank == 0 and cand_optim_path is not None) else None
    steps_map: dict[str, float] = {}
    if fh is not None:
        steps_map = json.loads((fh.metadata() or {}).get("steps_json", "{}"))
    acc = {t: [0.0, 0.0, 0.0, 0.0] for t in ("m", "v")}  # dot, ref_sq, cand_sq, diff_sq
    b_ref: dict[str, dict[str, float]] = {"m": {}, "v": {}}
    b_cand_file: dict[str, dict[str, float]] = {"m": {}, "v": {}}
    master = hashlib.sha256()
    pool = ThreadPoolExecutor(max_workers=8) if (rank == 0 and fh is not None) else None
    pending_o: list[tuple[str, float, Any, Any]] = []

    def _flush_opt_one() -> None:
        nk, nsv, fm, fv = pending_o.pop(0)
        master.update(
            nk.encode("utf-8")
            + b"\0"
            + f"{nsv:.1f}".encode("ascii")
            + b"\0"
            + fm.result().encode("ascii")
            + b"\0"
            + fv.result().encode("ascii")
            + b"\n"
        )

    try:
        for name, p in named_params:
            st = optimizer.state[p]
            futs: list[Any] = []
            bk = _block_key(name)
            for tag, key in (("m", "exp_avg"), ("v", "exp_avg_sq")):
                raw = st[key]
                ft = raw.full_tensor() if hasattr(raw, "full_tensor") else raw.detach()  # type: ignore[operator]
                if rank == 0:
                    dev_r = ft.device
                    rf = ft.detach().double().reshape(-1)
                    rv = float(torch.dot(rf, rf).item())
                    b_ref[tag][bk] = b_ref[tag].get(bk, 0.0) + rv
                    if fh is not None:
                        assert pool is not None
                        ct = fh.get_tensor(f"{name}__{tag}").contiguous().to(torch.float32)
                        futs.append(pool.submit(_sha256_cpu_f32, ct))
                        cg = ct.to(device=dev_r, dtype=torch.float32)
                        if not bool(torch.isfinite(cg).all().item()):
                            failures.append(f"step{step}.{adapter}.optim.{name}.{tag}: non-finite")
                        elif tag == "v" and cg.numel() > 0 and float(cg.min().item()) < 0.0:
                            failures.append(f"step{step}.{adapter}.optim.{name}.v: negative exp_avg_sq")
                        else:
                            cf = cg.double().reshape(-1)
                            cv_sq = float(torch.dot(cf, cf).item())
                            b_cand_file[tag][bk] = b_cand_file[tag].get(bk, 0.0) + cv_sq
                            df = cf - rf
                            acc[tag][0] += float(torch.dot(rf, cf).item())
                            acc[tag][1] += rv
                            acc[tag][2] += cv_sq
                            acc[tag][3] += float(torch.dot(df, df).item())
                            del cf, df
                        del cg, ct
                    del rf
                del ft
            if rank == 0 and fh is not None:
                pending_o.append((name, float(steps_map[name]), futs[0], futs[1]))
                if len(pending_o) >= 8:
                    _flush_opt_one()
        while pending_o:
            _flush_opt_one()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if fh is not None:
            fh.__exit__(None, None, None)

    if rank != 0:
        return {}, []

    stats: dict[str, Any] = {"full_file_checked": cand_optim_path is not None}
    for tag, lim_key in (("m", "adam_m_block_norm_rel_max"), ("v", "adam_v_block_norm_rel_max")):
        cand_bn = cand_optim_summary.get(f"{tag}_block_norms") or {}
        if set(cand_bn.keys()) != set(b_ref[tag].keys()):
            failures.append(f"step{step}.{adapter}.optim.{tag}_block_norms keys mismatch")
            continue
        worst_bnr = 0.0
        for bk, rsq in sorted(b_ref[tag].items()):
            rn = math.sqrt(rsq)
            cn = _as_float(cand_bn[bk], f"step{step}.{adapter}.{tag}_block_norms.{bk}")
            bnr = abs(cn - rn) / max(rn, 1e-12)
            worst_bnr = max(worst_bnr, bnr)
            if not _check_le(bnr, float(thr[lim_key])):
                failures.append(f"step{step}.{adapter}.optim.{bk}.{tag}_norm_rel={bnr:.6f} > {thr[lim_key]}")
        stats[f"{tag}_worst_block_norm_rel"] = worst_bnr

    if cand_optim_path is not None:
        got_dig = master.hexdigest()
        want_dig = str(cand_optim_summary.get("digest", ""))
        if got_dig != want_dig:
            failures.append(f"step{step}.{adapter}_optim: file sha256 {got_dig[:12]} != summary digest {want_dig[:12]}")
        for tag in ("m", "v"):
            cand_bn = cand_optim_summary.get(f"{tag}_block_norms") or {}
            for bk, csq in sorted(b_cand_file[tag].items()):
                fn = math.sqrt(csq)
                sn = _as_float(cand_bn.get(bk), f"step{step}.{adapter}.{tag}_block_norms.{bk}")
                if not math.isclose(fn, sn, rel_tol=1e-4, abs_tol=1e-7):
                    failures.append(f"step{step}.{adapter}.optim.{bk}.{tag}_block_norm file={fn:.6e} != summary={sn:.6e}")
        mdot, mrsq, mcsq, mdsq = acc["m"]
        vdot, vrsq, vcsq, vdsq = acc["v"]
        mrn, mcn = math.sqrt(mrsq), math.sqrt(mcsq)
        vrn, vcn = math.sqrt(vrsq), math.sqrt(vcsq)
        m_cos = mdot / max(mrn * mcn, 1e-12)
        m_nrel = abs(mcn - mrn) / max(mrn, 1e-12)
        v_cos = vdot / max(vrn * vcn, 1e-12)
        v_nrel = abs(vcn - vrn) / max(vrn, 1e-12)
        v_rl2 = math.sqrt(vdsq) / max(vrn, 1e-12)
        stats.update({"m_cosine": m_cos, "m_norm_rel": m_nrel, "v_cosine": v_cos, "v_norm_rel": v_nrel, "v_rel_l2": v_rl2})
        if not _check_ge(m_cos, float(thr["adam_m_cosine_min"])):
            failures.append(f"step{step}.{adapter}.adam_m_cosine={m_cos:.6f} < {thr['adam_m_cosine_min']}")
        if not _check_le(m_nrel, float(thr["adam_m_norm_rel_max"])):
            failures.append(f"step{step}.{adapter}.adam_m_norm_rel={m_nrel:.6f} > {thr['adam_m_norm_rel_max']}")
        if not _check_ge(v_cos, float(thr["adam_v_cosine_min"])):
            failures.append(f"step{step}.{adapter}.adam_v_cosine={v_cos:.6f} < {thr['adam_v_cosine_min']}")
        if not _check_le(v_nrel, float(thr["adam_v_norm_rel_max"])):
            failures.append(f"step{step}.{adapter}.adam_v_norm_rel={v_nrel:.6f} > {thr['adam_v_norm_rel_max']}")
        if not _check_le(v_rl2, float(thr["adam_v_rel_l2_max"])):
            failures.append(f"step{step}.{adapter}.adam_v_rel_l2={v_rl2:.6f} > {thr['adam_v_rel_l2_max']}")
    return stats, failures


def _load_optim_before_into_optimizer(
    named_params: list[tuple[str, torch.nn.Parameter]],
    optimizer: torch.optim.Optimizer,
    optim_path: Path,
    copy_fn: Any,
) -> None:
    with safe_open(str(optim_path), framework="pt", device="cpu") as fh:
        steps_map = json.loads((fh.metadata() or {})["steps_json"])
        with torch.no_grad():
            for name, p in named_params:
                st = optimizer.state[p]
                st["step"] = torch.tensor(float(steps_map[name]), dtype=torch.float32)
                m_buf = torch.empty_like(p, dtype=torch.float32)
                v_buf = torch.empty_like(p, dtype=torch.float32)
                copy_fn(m_buf, fh.get_tensor(f"{name}__m").contiguous().to(torch.float32))
                copy_fn(v_buf, fh.get_tensor(f"{name}__v").contiguous().to(torch.float32))
                st["exp_avg"] = m_buf
                st["exp_avg_sq"] = v_buf


def _snapshot_adapter_cpu(named_params: list[tuple[str, torch.nn.Parameter]], rank: int) -> tuple[dict[str, torch.Tensor] | None, str | None]:
    out: dict[str, torch.Tensor] | None = {} if rank == 0 else None
    master = hashlib.sha256()
    for name, p in named_params:
        ft = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()  # type: ignore[operator]
        if rank == 0:
            ct = ft.detach().cpu().contiguous().to(torch.float32)
            h = hashlib.sha256()
            if ct.numel() > 0:
                h.update(memoryview(ct.view(torch.uint8).numpy()))
            shp_s = ",".join(str(int(s)) for s in ct.shape)
            master.update(name.encode("utf-8") + b"\0" + shp_s.encode("ascii") + b"\0" + h.hexdigest().encode("ascii") + b"\n")
            assert out is not None
            out[name] = ct
        del ft
    return out, (master.hexdigest() if rank == 0 else None)


def _check_scalar_close(cand_v: float, ref_v: float, rel_lim: float, abs_lim: float, label: str, failures: list[str]) -> float:
    diff = abs(cand_v - ref_v)
    rel = diff / max(abs(ref_v), 1e-12)
    if not (math.isfinite(cand_v) and math.isfinite(ref_v) and (rel <= rel_lim or diff <= abs_lim)):
        failures.append(f"{label}: cand={cand_v:.6e} ref={ref_v:.6e} rel={rel:.4f} abs={diff:.4e}")
    return rel


def _run_replay(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler
    from anyflow.trainers.h3_anyflow2_rng import cpu_generator
    from anyflow.trainers.train_h3_t2va_shared import (
        AUDIO_SHIFT,
        FINAL_STEP_SIZE_SCALE,
        SharedH3AnyFlow2Runner,
        VIDEO_SHIFT,
        _clip_grad_norm_fp32,
        _copy_full_tensor_into_param,
        _grad_norm_to_tensor,
        _set_active_mode,
        build_shared_h3_model,
        latent_frames_to_num_frames,
        load_prompt_split,
        restore_rollout_snapshot,
    )

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != int(cfg["world_size"]):
        raise RuntimeError(f"oracle_audit replay requires WORLD_SIZE={cfg['world_size']}, got {world_size}")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    steps = sorted(int(x) for x in args.steps.split(",") if x.strip() != "")
    save_optim_steps = {int(x) for x in args.optim_steps.split(",") if x.strip() != ""} if args.optim_steps else set()
    ta = cfg["train_args"]
    gbs = int(args.global_batch_size or ta["global_batch_size"])
    lf = int(args.latent_frames or ta["latent_frames"])
    lh = int(args.latent_height or ta["latent_height"])
    lw = int(args.latent_width or ta["latent_width"])
    mirror_reg = bool(ta.get("regression_mirror_raw", True))
    thr = cfg["thresholds"]

    run_dir = Path(args.run_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve() if args.ref_dir else None
    run_sum = _read_json_nofollow(run_dir / "run_summary.json")
    ref_sum = _read_json_nofollow(ref_dir / "run_summary.json") if ref_dir is not None else None
    failures = validate_summary_schema(run_sum, cfg, args.expected_mode, int(args.expected_steps), steps, ref_sum)

    if failures:
        return {"mode": "replay", "passed": False, "bitwise": False, "measured_tier": None, "steps": steps, "failures": failures}

    # Pre-validate all required safetensors & witnesses before heavy GPU replay.
    disc_shapes = ref_sum["disc_init_param_shapes"] if ref_sum is not None else run_sum["disc_init_param_shapes"]
    gen_shapes = ref_sum["gen_init_param_shapes"] if ref_sum is not None else run_sum["gen_init_param_shapes"]
    disc_keys = sorted(disc_shapes.keys())
    gen_keys = sorted(gen_shapes.keys())
    contiguous_from_zero = steps == list(range(len(steps)))

    cand_witnesses: dict[int, dict[int, dict[str, Any]]] = {}
    pre_err: str | None = None
    if rank == 0:
        try:
            for st in steps:
                for ad, keys, shps in (("disc", disc_keys, disc_shapes), ("gen", gen_keys, gen_shapes)):
                    _verify_safetensors_header(run_dir / f"{ad}_state_step{st}_after.safetensors", keys, shps, _MAX_STATE_BYTES)
                    if st in save_optim_steps:
                        _verify_safetensors_header(
                            run_dir / f"{ad}_optim_step{st}_after.safetensors",
                            keys,
                            shps,
                            _MAX_OPTIM_BYTES,
                            is_optim=True,
                            expected_step=float(st + 1),
                        )
                cand_witnesses[st] = _load_pooled_witnesses(run_dir, st, world_size, gbs, mirror_reg)
            if not contiguous_from_zero:
                s0 = steps[0]
                for ad, keys, shps in (("disc", disc_keys, disc_shapes), ("gen", gen_keys, gen_shapes)):
                    _verify_safetensors_header(run_dir / f"{ad}_state_step{s0}_before.safetensors", keys, shps, _MAX_STATE_BYTES)
                    _verify_safetensors_header(
                        run_dir / f"{ad}_optim_step{s0}_before.safetensors",
                        keys,
                        shps,
                        _MAX_OPTIM_BYTES,
                        is_optim=True,
                        expected_step=float(s0),
                    )
                if s0 % int(ta["rollout_steps"]) != 0:
                    _load_pooled_rollout(run_dir, s0, world_size)
        except CandidateArtifactError as exc:
            pre_err = str(exc)
    err_box = [pre_err]
    dist.broadcast_object_list(err_box, src=0)
    if err_box[0] is not None:
        raise CandidateArtifactError(err_box[0])
    dist.barrier()

    model_dir = Path(_expand(str(ta["model_dir"])))
    vae_cfg = json.loads((model_dir / "vae/config.json").read_text(encoding="utf-8"))
    num_frames = latent_frames_to_num_frames(lf, vae_cfg)
    latent_shape = (24, lf, lh, lw)
    scheduler = H3FlowMapDiscreteScheduler.from_pretrained(
        str(model_dir), subfolder="scheduler", shift=VIDEO_SHIFT, final_step_size_scale=FINAL_STEP_SIZE_SCALE, local_files_only=True
    )
    audio_scheduler = H3FlowMapDiscreteScheduler.from_pretrained(
        str(model_dir), subfolder="audio_scheduler", shift=AUDIO_SHIFT, final_step_size_scale=FINAL_STEP_SIZE_SCALE, local_files_only=True
    )

    peft_model, gen_named, disc_named, tuner_layers = build_shared_h3_model(
        model_dir,
        lora_rank=int(ta["lora_rank"]),
        lora_alpha=float(ta["lora_alpha"]),
        num_horizon_basis=int(ta["num_horizon_basis"]),
        video_shift=VIDEO_SHIFT,
        audio_shift=AUDIO_SHIFT,
        enable_gradient_checkpointing=True,
        seed=int(ta["seed"]),
        device=device,
        world_size=world_size,
    )

    if args.fixture_manifest:
        fman = _read_json_nofollow(Path(args.fixture_manifest))
        fix_seed = int(fman["fixture_init_seed"])
        fix_std = float(fman["fixture_nonzero_b_std"])
        mc = cfg["model_contract"]
        if fix_seed != int(mc["fixture_init_seed"]) or not math.isclose(fix_std, float(mc["fixture_nonzero_b_std"]), rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError("fixture_manifest.json diverges from bench.json model_contract")
        with torch.no_grad():
            for named_list in (disc_named, gen_named):
                for norm, p in named_list:
                    if "lora_B" in norm:
                        gcpu = cpu_generator(fix_seed, "fixture_lora_B", norm)
                        noise = torch.randn(tuple(int(s) for s in p.shape), generator=gcpu, device="cpu", dtype=torch.float32) * fix_std
                        _copy_full_tensor_into_param(p, noise)

    # Verify initial model digest on rank 0 against candidate summary.
    _, oracle_disc_init_dig = _snapshot_adapter_cpu(disc_named, rank)
    _, oracle_gen_init_dig = _snapshot_adapter_cpu(gen_named, rank)
    if rank == 0:
        if run_sum["disc_init_digest"] != oracle_disc_init_dig:
            failures.append(f"disc_init_digest mismatch vs independent oracle ({run_sum['disc_init_digest'][:12]} != {str(oracle_disc_init_dig)[:12]})")
        if run_sum["gen_init_digest"] != oracle_gen_init_dig:
            failures.append(f"gen_init_digest mismatch vs independent oracle ({run_sum['gen_init_digest'][:12]} != {str(oracle_gen_init_dig)[:12]})")

    opt_d = torch.optim.AdamW(
        [p for _, p in disc_named],
        lr=float(ta["learning_rate_d"]),
        betas=(float(ta["adam_beta1"]), float(ta["adam_beta2"])),
        eps=float(ta["adam_eps"]),
        weight_decay=float(ta["weight_decay"]),
    )
    opt_g = torch.optim.AdamW(
        [p for _, p in gen_named],
        lr=float(ta["learning_rate_g"]),
        betas=(float(ta["adam_beta1"]), float(ta["adam_beta2"])),
        eps=float(ta["adam_eps"]),
        weight_decay=float(ta["weight_decay"]),
    )
    runner = SharedH3AnyFlow2Runner(
        peft_model,
        tuner_layers,
        scheduler,
        audio_scheduler,
        latent_shape=latent_shape,
        num_frames=num_frames,
        seed=int(ta["seed"]),
        device=device,
        trajectory_loss_weight=float(ta["trajectory_loss_weight"]),
        distribution_loss_weight=float(ta["distribution_loss_weight"]),
        audio_loss_weight=float(ta["audio_loss_weight"]),
        regression_mirror_raw=mirror_reg,
        rollout_steps=int(ta["rollout_steps"]),
    )
    samples = load_prompt_split(Path(args.data_json))
    samples_by_sid = {int(s["sample_idx"]): s for s in samples}
    per_rank = gbs // world_size
    grad_scale = 1.0 / float(per_rank)
    local_slots = list(range(rank * per_rank, (rank + 1) * per_rank))

    if not contiguous_from_zero:
        s0 = steps[0]
        with torch.no_grad():
            for ad, named_list in (("disc", disc_named), ("gen", gen_named)):
                with safe_open(str(run_dir / f"{ad}_state_step{s0}_before.safetensors"), framework="pt", device="cpu") as fh:
                    for name, p in named_list:
                        _copy_full_tensor_into_param(p, fh.get_tensor(name).contiguous().to(torch.float32))
        _load_optim_before_into_optimizer(disc_named, opt_d, run_dir / f"disc_optim_step{s0}_before.safetensors", _copy_full_tensor_into_param)
        _load_optim_before_into_optimizer(gen_named, opt_g, run_dir / f"gen_optim_step{s0}_before.safetensors", _copy_full_tensor_into_param)
        if s0 % int(ta["rollout_steps"]) != 0:
            merged_roll = _load_pooled_rollout(run_dir, s0, world_size)
            local_snap = {
                role: {sl: merged_roll[role][sl] for sl in local_slots if sl in merged_roll[role]}
                for role in ("fake", "generator")
            }
            restore_rollout_snapshot(runner, local_snap, samples_by_sid)
        dist.barrier()

    @torch.no_grad()
    def _predict_curv_zero_adapter(
        state_x: dict[str, Any],
        v_rows: torch.Tensor,
        a_rows: torch.Tensor,
        vt: torch.Tensor,
        at: torch.Tensor,
        vr: torch.Tensor,
        ar: torch.Tensor,
        vqt: torch.Tensor,
        aqt: torch.Tensor,
        vqr: torch.Tensor,
        aqr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate identical 128-basis curvature head & query layout with LoRA adapters disabled."""
        from anyflow.trainers.train_h3_t2va_shared import row_timestep_plan
        saved = [(ly._disable_adapters, getattr(ly, "_active_adapter", None)) for ly in tuner_layers]
        was_training = peft_model.training
        try:
            for ly in tuner_layers:
                ly._disable_adapters = True
            peft_model.eval()
            cond_x = state_x["condition"]
            ut, ur, uqt, uqr, ti = row_timestep_plan(
                cond_x, vt, at, device,
                video_r_timestep=vr, audio_r_timestep=ar,
                video_query_timesteps=vqt, audio_query_timesteps=aqt,
                video_query_r_timesteps=vqr, audio_query_r_timesteps=aqr,
            )
            return peft_model(
                hidden_states=v_rows[None],
                audio_hidden_states=a_rows[None],
                encoder_hidden_states=cond_x["prompt_embeds"],
                timestep=scheduler.convert_h3_timesteps(ut),
                r_timestep=scheduler.convert_h3_timesteps(ur),
                query_timesteps=scheduler.convert_h3_timesteps(uqt),
                query_r_timesteps=scheduler.convert_h3_timesteps(uqr),
                timestep_indices=ti,
                token_tags=cond_x["token_tags"],
                position_ids=cond_x["position_ids"],
                video_indices=cond_x["video_indices"],
                audio_indices=cond_x["audio_indices"],
                text_indices=cond_x["text_indices"],
                return_dict=False,
            )
        finally:
            for ly, (dis, act) in zip(tuner_layers, saved):
                ly._disable_adapters = dis
                if act is not None:
                    ly._active_adapter = act
            peft_model.train(was_training)

    step_reports: dict[str, Any] = {}
    cum_acc: dict[str, list[float]] = {"disc": [0.0, 0.0, 0.0, 0.0], "gen": [0.0, 0.0, 0.0, 0.0]}
    for step in steps:
        t_st = time.monotonic()
        base_offset = step * 2 * gbs
        rec_cand = run_sum["steps"][step]
        st_fail_before = len(failures)

        # Snapshot disc before D-step on rank 0 (freed right after D-step comparison to save CPU RAM).
        disc_before_cpu, _ = _snapshot_adapter_cpu(disc_named, rank)
        opt_d.zero_grad(set_to_none=True)
        d_m = torch.zeros(3, device=device, dtype=torch.float32)
        oracle_w_local: dict[int, dict[str, Any]] = {}
        stale_d_fake: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        stale_g_gen: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for i_loc, slot in enumerate(local_slots):
            peft_model.set_requires_gradient_sync(i_loc == len(local_slots) - 1)
            # Capture zero-adapter anchor through the identical 128-basis curvature head & query layout (step >= 1).
            state_d = runner.construct_state(step, "fake", slot, samples[base_offset + slot])
            curve_d, distill_d = runner.compute_student_curve(state_d, train_generator=False)
            inputs_d = runner.prepare_distribution_inputs(state_d, curve_d)
            if step >= 1 and i_loc == 0:
                vt_d = scheduler.apply_shift(state_d["t"])
                at_d = audio_scheduler.apply_shift(state_d["t"])
                z_d = torch.zeros_like(inputs_d["raw_timestep"])
                stv, sta = _predict_curv_zero_adapter(
                    state_d, inputs_d["video_rows"], inputs_d["audio_rows"],
                    inputs_d["video_timestep"], inputs_d["audio_timestep"], z_d, z_d,
                    vt_d.reshape(-1), at_d.reshape(-1),
                    inputs_d["video_query_r_timestep"].reshape(-1), inputs_d["audio_query_r_timestep"].reshape(-1),
                )
                stale_d_fake[slot] = (stv[0, 0].detach().float().cpu().contiguous(), sta[0, 0].detach().float().cpu().contiguous())
            v_fake, a_fake = runner.predict_fake_velocity(state_d, inputs_d, training=True)
            v_t = curve_d["video_clean"].detach().float() - inputs_d["video_noise"].detach().float()
            a_t = curve_d["audio_clean"].detach().float() - inputs_d["audio_noise"].detach().float()
            vl = F.mse_loss(v_fake, v_t)
            al = float(ta["audio_loss_weight"]) * F.mse_loss(a_fake, a_t)
            tot = vl + al
            _set_active_mode(peft_model, tuner_layers, "disc")
            peft_model.train(True)
            (tot * grad_scale).backward()
            vn, an = runner.update_rollout_state(state_d, distill_d)
            d_m[0].add_(vl.detach().float())
            d_m[1].add_(al.detach().float())
            d_m[2].add_(tot.detach().float())
            cond_d = state_d["condition"]
            oracle_w_local[slot] = {
                "slot": slot,
                "d_sample_idx": int(cond_d["sample_idx"]),
                "d_step_idx": int(state_d["step_idx"]),
                "d_text_len": int(cond_d["text_len"]),
                "latent_shape": list(latent_shape),
                "num_frames": num_frames,
                "num_audio_latents": int(cond_d["num_audio_latents"]),
                "d_q": float(curve_d["raw_timestep"].detach().cpu().item()),
                "d_tau": float(inputs_d["raw_timestep"].detach().cpu().item()),
                "d_video_fake_loss": float(vl.detach().cpu().item()),
                "d_audio_fake_loss": float(al.detach().cpu().item()),
                "d_student_v_to_r": distill_d["video_pred"].detach().cpu().contiguous(),
                "d_student_a_to_r": distill_d["audio_pred"].detach().cpu().contiguous(),
                "d_fake_v_pred": v_fake.detach().cpu().contiguous(),
                "d_fake_a_pred": a_fake.detach().cpu().contiguous(),
                "d_carry_v_after": vn.detach().cpu().contiguous(),
                "d_carry_a_after": an.detach().cpu().contiguous(),
            }
        peft_model.set_requires_gradient_sync(True)
        d_gn = float(_grad_norm_to_tensor(_clip_grad_norm_fp32([p for _, p in disc_named], float(ta["max_grad_norm"]))).cpu().item())

        # Capture pre-update `disc` (and zero-adapter `gen` for step >= 1) using identical 128-basis head & mirror query layout.
        pre_g_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for i_loc, slot in enumerate(local_slots):
                if i_loc == 0:
                    sg = runner.construct_state(step, "generator", slot, samples[base_offset + gbs + slot])
                    cg, _ = runner.compute_student_curve(sg, train_generator=False)
                    ig = runner.prepare_distribution_inputs(sg, cg)
                    fv_stale, fa_stale = runner.predict_fake_velocity(sg, ig, training=False)
                    pre_g_cache[slot] = (fv_stale.detach().cpu().contiguous(), fa_stale.detach().cpu().contiguous())
                    if step >= 1:
                        t_g, r_g = sg["t"], sg["r"]
                        q_g = cg["raw_timestep"]
                        vt_g, vq_g, vr_g = [scheduler.apply_shift(v) for v in (t_g, q_g, r_g)]
                        at_g, aq_g, ar_g = [audio_scheduler.apply_shift(v) for v in (t_g, q_g, r_g)]
                        vq_g, aq_g = vq_g.clamp(min=vr_g, max=vt_g), aq_g.clamp(min=ar_g, max=at_g)
                        vqt_g, vqr_g = torch.stack([vt_g, vt_g, vq_g]), torch.stack([vr_g, vq_g, vq_g])
                        aqt_g, aqr_g = torch.stack([at_g, at_g, aq_g]), torch.stack([ar_g, aq_g, aq_g])
                        if mirror_reg:
                            mq_g = (t_g + r_g - q_g).clamp(min=torch.nextafter(r_g, t_g), max=torch.nextafter(t_g, r_g))
                            mvt_g = scheduler.apply_shift(mq_g).clamp(min=vr_g, max=vt_g)
                            mat_g = audio_scheduler.apply_shift(mq_g).clamp(min=ar_g, max=at_g)
                            vqt_g = torch.cat([vqt_g, torch.stack([vt_g, mvt_g])])
                            vqr_g = torch.cat([vqr_g, mvt_g.expand(2)])
                            aqt_g = torch.cat([aqt_g, torch.stack([at_g, mat_g])])
                            aqr_g = torch.cat([aqr_g, mat_g.expand(2)])
                        zgv, zga = _predict_curv_zero_adapter(
                            sg, sg["video_rows"].detach(), sg["audio_rows"].detach(),
                            vt_g, at_g, vr_g, ar_g, vqt_g, aqt_g, vqr_g, aqr_g,
                        )
                        stale_g_gen[slot] = (zgv[0, 2].detach().float().cpu().contiguous(), zga[0, 2].detach().float().cpu().contiguous())

        opt_d.step()
        opt_d.zero_grad(set_to_none=True)

        cand_disc_prev = (
            run_dir / f"disc_state_step{step - 1}_after.safetensors"
            if (contiguous_from_zero and step > 0)
            else None
        )
        disc_after_path = run_dir / f"disc_state_step{step}_after.safetensors"
        disc_upd_stats, disc_upd_fail = _compare_adapter_state_streaming(
            "disc",
            step,
            disc_named,
            disc_before_cpu,
            None,
            disc_after_path,
            cand_disc_prev,
            str(rec_cand["disc_state"]["digest"]),
            thr,
            rank,
            cum_acc=cum_acc["disc"] if contiguous_from_zero else None,
        )
        failures.extend(disc_upd_fail)
        disc_before_cpu = None

        disc_opt_path = (run_dir / f"disc_optim_step{step}_after.safetensors") if (step in save_optim_steps) else None
        disc_opt_stats, disc_opt_fail = _compare_adapter_optim_streaming(
            "disc", step, disc_named, opt_d, disc_opt_path, rec_cand["disc_optim"], thr, rank
        )
        failures.extend(disc_opt_fail)

        # Sub-step inductive sync: after `disc` passes digest + strict update verification (leaving oracle's
        # own `opt_d` moments unreset), align oracle `disc` weights to verified `disc_after` so tiny backward
        # atomics variance is not multiplied by MiniMax-H3's 50-layer forward Jacobian during G-step.
        d_sync_box = [bool(len(disc_upd_fail) == 0) if rank == 0 else False]
        dist.broadcast_object_list(d_sync_box, src=0)
        if d_sync_box[0]:
            _load_adapter_state_from_safetensors(disc_named, disc_after_path, _copy_full_tensor_into_param)
        dist.barrier()

        # Snapshot gen before G-step on rank 0.
        gen_before_cpu, _ = _snapshot_adapter_cpu(gen_named, rank)
        opt_g.zero_grad(set_to_none=True)
        g_m = torch.zeros(5, device=device, dtype=torch.float32)
        for i_loc, slot in enumerate(local_slots):
            peft_model.set_requires_gradient_sync(i_loc == len(local_slots) - 1)
            gm, gw = runner.run_g_microbatch(step, slot, samples[base_offset + gbs + slot], grad_scale, record_witness=True)
            assert gw is not None
            g_m[0].add_(gm["g_video_reg_loss"])
            g_m[1].add_(gm["g_audio_reg_loss"])
            g_m[2].add_(gm["g_video_dist_loss"])
            g_m[3].add_(gm["g_audio_dist_loss"])
            g_m[4].add_(gm["g_total_loss"])
            for k, v in gw.items():
                if isinstance(v, torch.Tensor):
                    oracle_w_local[slot][k] = float(v.detach().cpu().item()) if v.ndim == 0 else v.detach().cpu().contiguous()
                else:
                    oracle_w_local[slot][k] = v
        peft_model.set_requires_gradient_sync(True)
        g_gn = float(_grad_norm_to_tensor(_clip_grad_norm_fp32([p for _, p in gen_named], float(ta["max_grad_norm"]))).cpu().item())
        opt_g.step()
        opt_g.zero_grad(set_to_none=True)

        packed = torch.cat([d_m, g_m]) / float(per_rank)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed.div_(float(world_size))
        mv = [float(x) for x in packed.detach().cpu().tolist()]

        cand_gen_prev = (
            run_dir / f"gen_state_step{step - 1}_after.safetensors"
            if (contiguous_from_zero and step > 0)
            else None
        )
        gen_after_path = run_dir / f"gen_state_step{step}_after.safetensors"
        gen_upd_stats, gen_upd_fail = _compare_adapter_state_streaming(
            "gen",
            step,
            gen_named,
            gen_before_cpu,
            None,
            gen_after_path,
            cand_gen_prev,
            str(rec_cand["gen_state"]["digest"]),
            thr,
            rank,
            cum_acc=cum_acc["gen"] if contiguous_from_zero else None,
        )
        failures.extend(gen_upd_fail)
        gen_before_cpu = None

        gen_opt_path = (run_dir / f"gen_optim_step{step}_after.safetensors") if (step in save_optim_steps) else None
        gen_opt_stats, gen_opt_fail = _compare_adapter_optim_streaming(
            "gen", step, gen_named, opt_g, gen_opt_path, rec_cand["gen_optim"], thr, rank
        )
        failures.extend(gen_opt_fail)

        gathered_w: list[Any] = [None for _ in range(world_size)]
        dist.gather_object((oracle_w_local, stale_d_fake, pre_g_cache, stale_g_gen), gathered_w if rank == 0 else None, dst=0)

        max_carry_rl2 = float("inf")
        min_carry_cos = -1.0
        if rank == 0:
            try:
                ow_all: dict[int, dict[str, Any]] = {}
                stale_d_all: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                stale_g_all: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                stale_gen_all: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for ow_r, sd_r, sg_r, sgen_r in gathered_w:
                    ow_all.update(ow_r)
                    stale_d_all.update(sd_r)
                    stale_g_all.update(sg_r)
                    stale_gen_all.update(sgen_r)
                cw_all = cand_witnesses[step]

                max_pred_rl2 = 0.0
                min_pred_cos = 1.0
                max_carry_rl2 = 0.0
                min_carry_cos = 1.0

                def _chk_fresh(label: str, cand_t: torch.Tensor, cur_t: torch.Tensor, stale_t: torch.Tensor) -> None:
                    if cand_t.shape != cur_t.shape or stale_t.shape != cur_t.shape:
                        return
                    sep = float(torch.linalg.vector_norm((cur_t - stale_t).double()).item())
                    d_cur = float(torch.linalg.vector_norm((cand_t - cur_t).double()).item())
                    d_stl = float(torch.linalg.vector_norm((cand_t - stale_t).double()).item())
                    if sep >= float(thr["stale_min_pred_diff"]) and d_cur > float(thr["stale_margin_ratio"]) * d_stl:
                        failures.append(f"{label}: stale adapter anchor (d_cur={d_cur:.4e}, d_stale={d_stl:.4e}, sep={sep:.4e})")

                for slot in range(gbs):
                    cw = cw_all[slot]
                    ow = ow_all[slot]
                    for mk in ("d_sample_idx", "g_sample_idx", "d_step_idx", "g_step_idx", "d_text_len", "g_text_len", "latent_shape", "num_frames", "num_audio_latents"):
                        if cw[mk] != ow[mk]:
                            failures.append(f"step{step}.slot{slot}.{mk}: cand={cw[mk]!r} != oracle={ow[mk]!r}")
                    for tk in ("d_q", "d_tau", "g_q", "g_tau"):
                        cv, ov = _as_float(cw[tk], f"step{step}.slot{slot}.{tk}"), float(ow[tk])
                        if abs(cv - ov) > float(thr["scalar_time_abs_max"]):
                            failures.append(f"step{step}.slot{slot}.{tk}: cand={cv} != oracle={ov}")
                    for pk in _PRED_TENSOR_KEYS:
                        if pk not in ow:
                            continue
                        rel, cos = _tensor_rel_l2_cos(cw[pk], ow[pk])
                        max_pred_rl2 = max(max_pred_rl2, rel)
                        min_pred_cos = min(min_pred_cos, cos)
                        if not _check_le(rel, float(thr["pred_rel_l2_max"])) or not _check_ge(cos, float(thr["pred_cosine_min"])):
                            failures.append(f"step{step}.slot{slot}.{pk}: rel_l2={rel:.5f} cos={cos:.6f}")
                    for ck in _CARRY_TENSOR_KEYS:
                        rel, cos = _tensor_rel_l2_cos(cw[ck], ow[ck])
                        max_carry_rl2 = max(max_carry_rl2, rel)
                        min_carry_cos = min(min_carry_cos, cos)
                        if not _check_le(rel, float(thr["carry_rel_l2_max"])) or not _check_ge(cos, float(thr["carry_cosine_min"])):
                            failures.append(f"step{step}.slot{slot}.{ck}: rel_l2={rel:.5f} cos={cos:.6f}")
                    for lk, rl, al in (
                        ("d_video_fake_loss", float(thr["loss_rel_max"]), float(thr["loss_abs_max"])),
                        ("d_audio_fake_loss", float(thr["loss_rel_max"]), float(thr["loss_abs_max"])),
                        ("g_video_reg_loss", float(thr["loss_rel_max"]), float(thr["loss_abs_max"])),
                        ("g_audio_reg_loss", float(thr["loss_rel_max"]), float(thr["loss_abs_max"])),
                        ("g_video_mirror_loss", float(thr["loss_rel_max"]), float(thr["loss_abs_max"])),
                        ("g_audio_mirror_loss", float(thr["loss_rel_max"]), float(thr["loss_abs_max"])),
                        ("g_video_dist_loss", float(thr["dist_loss_rel_max"]), float(thr["dist_loss_abs_max"])),
                        ("g_audio_dist_loss", float(thr["dist_loss_rel_max"]), float(thr["dist_loss_abs_max"])),
                    ):
                        _check_scalar_close(_as_float(cw[lk], lk), float(ow[lk]), rl, al, f"step{step}.slot{slot}.{lk}", failures)

                    v_p_int = float(F.mse_loss(cw["g_student_v_q"].float(), cw["g_teacher_v_q"].float()).item()) if cw["g_student_v_q"].shape == cw["g_teacher_v_q"].shape else float("inf")
                    a_p_int = float(ta["audio_loss_weight"]) * float(F.mse_loss(cw["g_student_a_q"].float(), cw["g_teacher_a_q"].float()).item()) if cw["g_student_a_q"].shape == cw["g_teacher_a_q"].shape else float("inf")
                    if mirror_reg:
                        v_m_int = float(F.mse_loss(cw["g_student_v_mq"].float(), cw["g_teacher_v_mq"].float()).item()) if cw["g_student_v_mq"].shape == cw["g_teacher_v_mq"].shape else float("inf")
                        a_m_int = float(ta["audio_loss_weight"]) * float(F.mse_loss(cw["g_student_a_mq"].float(), cw["g_teacher_a_mq"].float()).item()) if cw["g_student_a_mq"].shape == cw["g_teacher_a_mq"].shape else float("inf")
                        _check_scalar_close(_as_float(cw["g_video_mirror_loss"], "g_v_m"), v_m_int, 1e-3, 1e-5, f"step{step}.slot{slot}.g_v_mirror_internal", failures)
                        _check_scalar_close(_as_float(cw["g_audio_mirror_loss"], "g_a_m"), a_m_int, 1e-3, 1e-5, f"step{step}.slot{slot}.g_a_mirror_internal", failures)
                        v_reg_int = float(ta["trajectory_loss_weight"]) * 0.5 * (v_p_int + v_m_int)
                        a_reg_int = float(ta["trajectory_loss_weight"]) * 0.5 * (a_p_int + a_m_int)
                    else:
                        v_reg_int = float(ta["trajectory_loss_weight"]) * v_p_int
                        a_reg_int = float(ta["trajectory_loss_weight"]) * a_p_int
                    _check_scalar_close(_as_float(cw["g_video_reg_loss"], "g_v_reg"), v_reg_int, 1e-3, 1e-5, f"step{step}.slot{slot}.g_v_reg_internal", failures)
                    _check_scalar_close(_as_float(cw["g_audio_reg_loss"], "g_a_reg"), a_reg_int, 1e-3, 1e-5, f"step{step}.slot{slot}.g_a_reg_internal", failures)

                    if slot in stale_g_all:
                        _chk_fresh(f"step{step}.slot{slot} (disc video inside G-step)", cw["g_fake_v_dist"], ow["g_fake_v_dist"], stale_g_all[slot][0])
                        _chk_fresh(f"step{step}.slot{slot} (disc audio inside G-step)", cw["g_fake_a_dist"], ow["g_fake_a_dist"], stale_g_all[slot][1])
                    if slot in stale_d_all:
                        _chk_fresh(f"step{step}.slot{slot} (disc video inside D-step)", cw["d_fake_v_pred"], ow["d_fake_v_pred"], stale_d_all[slot][0])
                        _chk_fresh(f"step{step}.slot{slot} (disc audio inside D-step)", cw["d_fake_a_pred"], ow["d_fake_a_pred"], stale_d_all[slot][1])
                    if slot in stale_gen_all:
                        _chk_fresh(f"step{step}.slot{slot} (gen video inside G-step)", cw["g_student_v_q"], ow["g_student_v_q"], stale_gen_all[slot][0])
                        _chk_fresh(f"step{step}.slot{slot} (gen audio inside G-step)", cw["g_student_a_q"], ow["g_student_a_q"], stale_gen_all[slot][1])

                metric_names = (
                    "d_video_fake_loss",
                    "d_audio_fake_loss",
                    "d_total_loss",
                    "g_video_reg_loss",
                    "g_audio_reg_loss",
                    "g_video_dist_loss",
                    "g_audio_dist_loss",
                    "g_total_loss",
                )
                max_loss_rel = 0.0
                for idx_m, mname in enumerate(metric_names):
                    is_dist = "dist_loss" in mname
                    rl = float(thr["dist_loss_rel_max"]) if is_dist else float(thr["loss_rel_max"])
                    al = float(thr["dist_loss_abs_max"]) if is_dist else float(thr["loss_abs_max"])
                    r_err = _check_scalar_close(float(rec_cand[mname]), mv[idx_m], rl, al, f"step{step}.{mname}", failures)
                    if not is_dist:
                        max_loss_rel = max(max_loss_rel, r_err)
                    if mname in cw_all[0]:
                        slot_mean = sum(float(cw_all[s][mname]) for s in range(gbs)) / float(gbs)
                        _check_scalar_close(float(rec_cand[mname]), slot_mean, 1e-4, 1e-6, f"step{step}.{mname}_vs_slots", failures)

                _check_scalar_close(float(rec_cand["d_grad_norm"]), d_gn, float(thr["grad_norm_rel_max"]), 1e-6, f"step{step}.d_grad_norm", failures)
                _check_scalar_close(float(rec_cand["g_grad_norm"]), g_gn, float(thr["grad_norm_rel_max"]), 1e-6, f"step{step}.g_grad_norm", failures)

                step_reports[str(step)] = {
                    "passed": len(failures) == st_fail_before,
                    "elapsed_sec": round(time.monotonic() - t_st, 2),
                    "max_pred_rel_l2": max_pred_rl2,
                    "min_pred_cosine": min_pred_cos,
                    "max_carry_rel_l2": max_carry_rl2,
                    "min_carry_cosine": min_carry_cos,
                    "max_loss_rel": max_loss_rel,
                    "oracle_d_grad_norm": d_gn,
                    "cand_d_grad_norm": float(rec_cand["d_grad_norm"]),
                    "oracle_g_grad_norm": g_gn,
                    "cand_g_grad_norm": float(rec_cand["g_grad_norm"]),
                    "disc_update": disc_upd_stats,
                    "gen_update": gen_upd_stats,
                    "disc_optim": disc_opt_stats,
                    "gen_optim": gen_opt_stats,
                }
            except CandidateArtifactError as exc:
                failures.append(f"step{step}: {exc}")
                max_carry_rl2 = float("inf")
                min_carry_cos = -1.0
        if contiguous_from_zero and step != steps[-1]:
            sync_payload: list[Any] = [False, None]
            if rank == 0:
                g_ok = len(gen_upd_fail) == 0
                c_ok = _check_le(max_carry_rl2, float(thr["carry_rel_l2_max"])) and _check_ge(min_carry_cos, float(thr["carry_cosine_min"]))
                carry_map = None
                if c_ok and (step + 1) % int(ta["rollout_steps"]) != 0:
                    carry_map = {
                        sl: (
                            cand_witnesses[step][sl]["d_carry_v_after"].detach().contiguous().cpu().to(torch.float32),
                            cand_witnesses[step][sl]["d_carry_a_after"].detach().contiguous().cpu().to(torch.float32),
                            cand_witnesses[step][sl]["g_carry_v_after"].detach().contiguous().cpu().to(torch.float32),
                            cand_witnesses[step][sl]["g_carry_a_after"].detach().contiguous().cpu().to(torch.float32),
                        )
                        for sl in range(gbs)
                    }
                sync_payload = [g_ok, carry_map]
            dist.broadcast_object_list(sync_payload, src=0)
            if sync_payload[0]:
                _load_adapter_state_from_safetensors(gen_named, gen_after_path, _copy_full_tensor_into_param)
            if isinstance(sync_payload[1], dict):
                for sl in local_slots:
                    dv_c, da_c, gv_c, ga_c = sync_payload[1][sl]
                    if sl in runner.rollout_states["fake"]:
                        runner.rollout_states["fake"][sl]["video_rows"] = dv_c.to(device=device, dtype=torch.float32)
                        runner.rollout_states["fake"][sl]["audio_rows"] = da_c.to(device=device, dtype=torch.float32)
                    if sl in runner.rollout_states["generator"]:
                        runner.rollout_states["generator"][sl]["video_rows"] = gv_c.to(device=device, dtype=torch.float32)
                        runner.rollout_states["generator"][sl]["audio_rows"] = ga_c.to(device=device, dtype=torch.float32)
        dist.barrier()

    passed = len(failures) == 0
    return {
        "mode": "replay",
        "inductive_contiguous": contiguous_from_zero,
        "passed": passed,
        "bitwise": False,
        "measured_tier": "N1" if passed else None,
        "steps": steps,
        "optim_steps": sorted(save_optim_steps),
        "step_reports": step_reports,
        "failures": failures[:50],
        "total_failures": len(failures),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-json", type=Path, required=True)
    ap.add_argument("--mode", choices=("bitwise", "replay"), required=True)
    ap.add_argument("--expected-mode", type=str, required=True)
    ap.add_argument("--expected-steps", type=int, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, default=None)
    ap.add_argument("--data-json", type=Path, default=None)
    ap.add_argument("--fixture-manifest", type=Path, default=None)
    ap.add_argument("--global-batch-size", type=int, default=None)
    ap.add_argument("--latent-frames", type=int, default=None)
    ap.add_argument("--latent-height", type=int, default=None)
    ap.add_argument("--latent-width", type=int, default=None)
    ap.add_argument("--steps", type=str, required=True)
    ap.add_argument("--optim-steps", type=str, default="")
    ap.add_argument("--digest-only", action="store_true", default=False)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.bench_json.read_text(encoding="utf-8"))
    ta = cfg["train_args"]
    steps = sorted(int(x) for x in args.steps.split(",") if x.strip() != "")
    gbs = int(args.global_batch_size or ta["global_batch_size"])
    mirror_reg = bool(ta.get("regression_mirror_raw", True))

    if args.mode == "bitwise":
        assert args.ref_dir is not None
        try:
            res = _run_bitwise(
                cfg, args.run_dir.resolve(), args.ref_dir.resolve(),
                args.expected_mode, int(args.expected_steps), steps, gbs, mirror_reg, bool(args.digest_only),
            )
        except CandidateArtifactError as exc:
            res = {"mode": "bitwise", "passed": False, "bitwise": False, "measured_tier": None, "steps": steps, "failures": [str(exc)], "candidate_artifact_error": True}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(_sanitize_json(res), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0 if res.get("passed") else 1

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device, timeout=datetime.timedelta(seconds=900))
    try:
        try:
            res = _run_replay(args, cfg)
        except CandidateArtifactError as exc:
            res = {"mode": "replay", "passed": False, "bitwise": False, "measured_tier": None, "steps": steps, "failures": [str(exc)], "candidate_artifact_error": True}
        if rank == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_name(f".{args.out.name}.tmp")
            tmp.write_text(json.dumps(_sanitize_json(res), indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(tmp, args.out)
        dist.barrier()
        ok_t = torch.tensor([1 if (rank == 0 and res.get("passed")) else 0], device=device, dtype=torch.int32)
        dist.broadcast(ok_t, src=0)
        return 0 if int(ok_t.item()) == 1 else 1
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
