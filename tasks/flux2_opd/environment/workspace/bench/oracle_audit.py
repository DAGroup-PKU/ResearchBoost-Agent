"""Frozen reference oracle auditor for researchboost/flux2_opd.

Always executed as root (during final grading) under ``/opt/flux2-env/bin/python -I``
using ONLY untouched reference code in ``/opt/researchboost/ws/targets/reference``.
Every candidate tensor file is loaded strictly via ``weights_only=True`` after
non-symlink, regular-file, and byte-size validation.

Verifies:
  1. Summary schema, exact optimizer hyperparameters (lr, betas, eps, weight_decay),
     exact 1 optimizer step per OPD step, cross-rank parameter identity, init_digest
     anchoring against the frozen FLUX.2-klein-base-4B checkpoint, and strict raw
     dtype compliance (bf16/fp32 only; fp32 student master weights & AdamW moments).
  2. Tier N0 bitwise fast-path via full fp32 state_digest, optim_digest, loss,
     grad_norm, and exact witness equality against frozen reference records.
  3. Online Qwen3-4B prompt-embedding replay from the frozen dataset's raw prompt
     strings and empty negative prompt ("").
  4. Independent frozen teacher multi-step CFG=4.0 align_sigmas ODE replay from
     candidate student_latents[idx] using oracle Qwen3-4B embeddings.
  5. Single-step student ODE transition forcing over 0..max(distill_indices)
     (permitting dead-tail truncation past max(distill_indices) while catching
     velocity errors, post-logging Euler bias, and fabricated trajectories).
  6. On-policy weight freshness for step >= 1 across both 1024x1024 and 512x768
     resolutions (verifying predictions match W_before significantly better than
     stale W_init and W_prev).
  7. Full reference student forward/backward/clip/AdamW replay on audited steps,
     checking loss, grad_norm, global & per-block delta-W cosine/norm/rel-L2,
     and AdamW exp_avg / exp_avg_sq step counters, cosines, norms, and rel-L2.
  8. Frozen step-0 OPD fixture training replay independent of candidate rollout.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any

import torch

WS = Path("/opt/researchboost/ws")
REF_TREE = WS / "targets/reference"
sys.path.insert(0, str(REF_TREE))

from diffsynth.core import ModelConfig  # noqa: E402
from diffsynth.pipelines.flux2_image import (  # noqa: E402
    Flux2ImagePipeline,
    Flux2Unit_Qwen3PromptEmbedder,
    model_fn_flux2,
)
from examples.flux2.model_training.special.opd.flux2_opd_rng import (  # noqa: E402
    sample_distill_indices,
    sample_initial_noise,
)
from examples.flux2.model_training.special.opd.train_opd_full import (  # noqa: E402
    align_sigmas,
    get_step_batch,
    parse_float_list,
)

_TRUSTED_SYMLINK_PREFIXES = (
    "/opt/researchboost/assets/",
    "/opt/researchboost/ws/",
    "/opt/researchboost/prep-pack/",
)
_MAX_JSON_BYTES = 32 << 20
_MAX_WITNESS_BYTES = 4 << 30
_MAX_STATE_BYTES = 20 << 30
_MAX_OPTIM_BYTES = 40 << 30

_REQUIRED_WITNESS_KEYS = frozenset(
    {
        "prompt_idx",
        "prompt",
        "height",
        "width",
        "distill_indices",
        "initial_noise",
        "prompt_embeds",
        "neg_prompt_embeds",
        "student_latents",
        "student_rollout_velocities",
        "teacher_outputs",
        "student_outputs",
    }
)


class CandidateArtifactError(RuntimeError):
    """Raised when candidate-supplied summary, witness, state, or optimizer files are missing or malformed."""


def _expand(path_str: str) -> str:
    return path_str.replace("$ASSETS", os.environ["ASSETS"])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_one_tensor(args: tuple[str, torch.Tensor, str]) -> bytes:
    k, t, extra = args
    tc = t.contiguous()
    h = hashlib.sha256()
    h.update(k.encode("utf-8"))
    if extra:
        h.update(extra.encode("utf-8"))
    h.update(str(tuple(tc.shape)).encode("utf-8"))
    h.update(str(tc.dtype).encode("utf-8"))
    h.update(memoryview(tc.view(torch.uint8).numpy()))
    return h.digest()


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    keys = sorted(sd.keys())
    with ThreadPoolExecutor(max_workers=8) as pool:
        digests = list(pool.map(_hash_one_tensor, [(k, sd[k], "") for k in keys]))
    h = hashlib.sha256()
    for d in digests:
        h.update(d)
    return h.hexdigest()


def _open_state_safetensors_verified(
    path: Path, expected_shapes: dict[str, tuple[int, ...]]
):
    """Validate safetensors header (keys, F32 dtype, exact shapes) before mapping/reading tensors."""
    from safetensors import safe_open

    _check_regular_path(path, allow_trusted_symlink=False, max_bytes=_MAX_STATE_BYTES)
    try:
        fh = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed safetensors open of {path.name}: {exc}") from exc
    got_keys = set(fh.keys())
    want_keys = set(expected_shapes.keys())
    if got_keys != want_keys:
        raise CandidateArtifactError(
            f"{path.name}: key mismatch (missing={len(want_keys - got_keys)}, extra={len(got_keys - want_keys)})"
        )
    for k, want_shape in expected_shapes.items():
        sl = fh.get_slice(k)
        dt = str(sl.get_dtype())
        sh = tuple(int(x) for x in sl.get_shape())
        if dt != "F32":
            raise CandidateArtifactError(f"{path.name}: param {k!r} header dtype {dt} != F32")
        if sh != want_shape:
            raise CandidateArtifactError(f"{path.name}: param {k!r} header shape {sh} != {want_shape}")
    return fh


def _open_optim_safetensors_verified(
    path: Path, expected_shapes: dict[str, tuple[int, ...]], expected_step: float
):
    """Validate optimizer safetensors header (m::/v:: keys, F32 dtype, exact shapes, step metadata) before reading."""
    from safetensors import safe_open

    _check_regular_path(path, allow_trusted_symlink=False, max_bytes=_MAX_OPTIM_BYTES)
    try:
        fh = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed safetensors open of {path.name}: {exc}") from exc
    meta = fh.metadata() or {}
    try:
        steps_map = json.loads(meta["steps_json"])
        if not isinstance(steps_map, dict):
            raise ValueError("steps_json is not a dict")
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"{path.name}: missing or invalid steps_json metadata: {exc}") from exc
    want_keys = {f"m::{k}" for k in expected_shapes} | {f"v::{k}" for k in expected_shapes}
    got_keys = set(fh.keys())
    if got_keys != want_keys:
        raise CandidateArtifactError(
            f"{path.name}: optim key mismatch (missing={len(want_keys - got_keys)}, extra={len(got_keys - want_keys)})"
        )
    for k, want_shape in expected_shapes.items():
        sv = _as_finite_float(steps_map.get(k), f"{path.name}:{k}.step")
        if not math.isclose(sv, expected_step, abs_tol=1e-6):
            raise CandidateArtifactError(f"{path.name}: optim {k}.step={sv} != expected {expected_step}")
        for pfx in ("m::", "v::"):
            sl = fh.get_slice(pfx + k)
            if str(sl.get_dtype()) != "F32":
                raise CandidateArtifactError(f"{path.name}: {pfx}{k} header dtype {sl.get_dtype()} != F32")
            if tuple(int(x) for x in sl.get_shape()) != want_shape:
                raise CandidateArtifactError(f"{path.name}: {pfx}{k} header shape {tuple(sl.get_shape())} != {want_shape}")
    return fh, steps_map


def _load_state_safetensors(path: Path, expected_shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with _open_state_safetensors_verified(path, expected_shapes) as fh:
        for k in sorted(expected_shapes.keys()):
            t = fh.get_tensor(k)
            if not torch.isfinite(t).all():
                raise CandidateArtifactError(f"{path.name}: param {k!r} contains NaN/Inf")
            out[k] = t.clone().contiguous()
    return out


def _load_optim_safetensors(
    path: Path, expected_shapes: dict[str, tuple[int, ...]], expected_step: float
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with _open_optim_safetensors_verified(path, expected_shapes, expected_step)[0] as fh:
        for k in sorted(expected_shapes.keys()):
            m = fh.get_tensor(f"m::{k}")
            v = fh.get_tensor(f"v::{k}")
            if not torch.isfinite(m).all() or not torch.isfinite(v).all():
                raise CandidateArtifactError(f"{path.name}: optim {k!r} contains NaN/Inf")
            if bool((v < 0).any().item()):
                raise CandidateArtifactError(f"{path.name}: optim {k!r}.exp_avg_sq contains negative entries")
            out[k] = {"step": expected_step, "exp_avg": m.clone().contiguous(), "exp_avg_sq": v.clone().contiguous()}
    return out


def _stream_state_sha256(path: Path, expected_shapes: dict[str, tuple[int, ...]]) -> str:
    with _open_state_safetensors_verified(path, expected_shapes) as fh:
        def _one(k: str) -> bytes:
            t = fh.get_tensor(k)
            if not torch.isfinite(t).all():
                raise CandidateArtifactError(f"{path.name}: param {k!r} contains NaN/Inf")
            return _hash_one_tensor((k, t, ""))
        with ThreadPoolExecutor(max_workers=8) as pool:
            digests = list(pool.map(_one, sorted(expected_shapes.keys())))
    h = hashlib.sha256()
    for d in digests:
        h.update(d)
    return h.hexdigest()


def _stream_optim_sha256(path: Path, expected_shapes: dict[str, tuple[int, ...]], expected_step: float) -> str:
    fh, steps_map = _open_optim_safetensors_verified(path, expected_shapes, expected_step)
    with fh:
        tasks = [(k, sk, pfx) for k in sorted(expected_shapes.keys()) for sk, pfx in (("exp_avg", "m::"), ("exp_avg_sq", "v::"))]
        def _one(item: tuple[str, str, str]) -> bytes:
            k, sk, pfx = item
            t = fh.get_tensor(pfx + k)
            if not torch.isfinite(t).all():
                raise CandidateArtifactError(f"{path.name}: optim {k!r}.{sk} contains NaN/Inf")
            if sk == "exp_avg_sq" and bool((t < 0).any().item()):
                raise CandidateArtifactError(f"{path.name}: optim {k!r}.exp_avg_sq contains negative entries")
            return _hash_one_tensor((k, t, f"step={float(steps_map[k]):.1f}:{sk}"))
        with ThreadPoolExecutor(max_workers=8) as pool:
            digests = list(pool.map(_one, tasks))
    h = hashlib.sha256()
    for d in digests:
        h.update(d)
    return h.hexdigest()


def _optim_state_sha256(osd: dict[str, dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for k in sorted(osd.keys()):
        entry = osd[k]
        h.update(k.encode("utf-8"))
        h.update(f"step={float(entry.get('step', 0.0)):.1f}".encode("utf-8"))
        for sk in ("exp_avg", "exp_avg_sq"):
            t = entry.get(sk)
            if isinstance(t, torch.Tensor):
                tc = t.contiguous()
                h.update(sk.encode("utf-8"))
                h.update(str(tuple(tc.shape)).encode("utf-8"))
                h.update(str(tc.dtype).encode("utf-8"))
                h.update(tc.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _open_regular_fd(path: Path, *, allow_trusted_symlink: bool, max_bytes: int) -> int:
    """Open a regular file without TOCTOU pathname re-open, rejecting untrusted symlinks."""
    target = path
    try:
        lst = os.lstat(path)
    except OSError as exc:
        raise CandidateArtifactError(f"Missing or unreadable artifact {path.name}: {exc}") from exc
    if stat.S_ISLNK(lst.st_mode):
        if not allow_trusted_symlink:
            raise CandidateArtifactError(f"Refusing symlink artifact {path.name}")
        real = os.path.realpath(path)
        if not any(real.startswith(pfx) for pfx in _TRUSTED_SYMLINK_PREFIXES):
            raise CandidateArtifactError(f"Trusted symlink escapes allowed roots: {path.name} -> {real}")
        target = Path(real)
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(target), flags)
    except OSError as exc:
        raise CandidateArtifactError(f"Cannot safely open artifact {path.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CandidateArtifactError(f"Artifact is not a regular file: {path.name}")
        if st.st_size > max_bytes:
            raise CandidateArtifactError(f"Artifact {path.name} exceeds size limit ({st.st_size} > {max_bytes})")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _check_regular_path(path: Path, *, allow_trusted_symlink: bool, max_bytes: int) -> None:
    fd = _open_regular_fd(path, allow_trusted_symlink=allow_trusted_symlink, max_bytes=max_bytes)
    os.close(fd)


def _safe_read_json(path: Path, *, allow_trusted_symlink: bool = False, max_bytes: int = _MAX_JSON_BYTES) -> dict[str, Any]:
    fd = _open_regular_fd(path, allow_trusted_symlink=allow_trusted_symlink, max_bytes=max_bytes)
    try:
        with os.fdopen(fd, "rb") as f:
            raw = f.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise CandidateArtifactError(f"JSON artifact {path.name} exceeded size limit ({max_bytes})")
        data = json.loads(raw.decode("utf-8"))
    except CandidateArtifactError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CandidateArtifactError(f"Malformed JSON in {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise CandidateArtifactError(f"JSON root in {path.name} must be an object")
    return data


def _safe_load_pt(path: Path, *, allow_trusted_symlink: bool = False, max_bytes: int = _MAX_STATE_BYTES) -> Any:
    fd = _open_regular_fd(path, allow_trusted_symlink=allow_trusted_symlink, max_bytes=max_bytes)
    try:
        with os.fdopen(fd, "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=True)
    except CandidateArtifactError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed safe weights_only=True load of {path.name}: {exc}") from exc


def _check_le(val: float, limit: float, label: str, failures: list[str]) -> None:
    if (not math.isfinite(val)) or val > limit:
        failures.append(f"{label}={val:.6f} > {limit}")


def _check_ge(val: float, limit: float, label: str, failures: list[str]) -> None:
    if (not math.isfinite(val)) or val < limit:
        failures.append(f"{label}={val:.6f} < {limit}")


def _check_tensor_meta(
    t: Any,
    src_name: str,
    label: str,
    *,
    want_dtype: torch.dtype | None = None,
    want_shape: tuple[int, ...] | None = None,
    max_elems: int | None = None,
    non_negative: bool = False,
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_floating_point():
        raise CandidateArtifactError(f"{src_name}: {label} must be floating Tensor")
    if t.is_meta or t.is_sparse or t.layout != torch.strided:
        raise CandidateArtifactError(f"{src_name}: {label} must be dense strided CPU Tensor")
    if want_dtype is not None and t.dtype != want_dtype:
        raise CandidateArtifactError(f"{src_name}: {label} dtype {t.dtype} != {want_dtype}")
    if want_shape is not None and tuple(t.shape) != want_shape:
        raise CandidateArtifactError(f"{src_name}: {label} shape {tuple(t.shape)} != {want_shape}")
    if max_elems is not None and t.numel() > max_elems:
        raise CandidateArtifactError(f"{src_name}: {label} numel {t.numel()} > {max_elems}")
    try:
        storage_bytes = t.untyped_storage().nbytes()
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"{src_name}: {label} invalid storage: {exc}") from exc
    if storage_bytes > max(t.numel() * t.element_size() + 4096, 64 << 20):
        raise CandidateArtifactError(f"{src_name}: {label} oversized underlying storage ({storage_bytes} bytes)")
    if not torch.isfinite(t).all():
        raise CandidateArtifactError(f"{src_name}: {label} contains NaN/Inf")
    if non_negative and bool((t < 0).any().item()):
        raise CandidateArtifactError(f"{src_name}: {label} contains negative entries")
    return t


def _as_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CandidateArtifactError(f"Malformed {label}: expected number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise CandidateArtifactError(f"Non-finite {label}: {val!r}")
    return fv


def _validate_witness_item(w: Any, src_name: str, *, require_student_outputs: bool = True) -> dict[str, Any]:
    if not isinstance(w, dict):
        raise CandidateArtifactError(f"{src_name}: witness entry must be dict, got {type(w).__name__}")
    req = _REQUIRED_WITNESS_KEYS if require_student_outputs else (_REQUIRED_WITNESS_KEYS - {"student_outputs"})
    missing = req - set(w.keys())
    if missing:
        raise CandidateArtifactError(f"{src_name}: witness missing keys {sorted(missing)}")
    for ik in ("prompt_idx", "height", "width"):
        if type(w[ik]) is not int:
            raise CandidateArtifactError(f"{src_name}: {ik} must be int, got {type(w[ik]).__name__}")
    if not isinstance(w["prompt"], str) or len(w["prompt"]) > 16384:
        raise CandidateArtifactError(f"{src_name}: prompt must be str (<= 16384 chars)")
    d_idx = w["distill_indices"]
    if not isinstance(d_idx, list) or not d_idx or not all(type(x) is int for x in d_idx):
        raise CandidateArtifactError(f"{src_name}: distill_indices must be non-empty list[int]")
    tkeys = [
        "initial_noise",
        "prompt_embeds",
        "neg_prompt_embeds",
        "student_latents",
        "student_rollout_velocities",
        "teacher_outputs",
    ]
    if require_student_outputs:
        tkeys.append("student_outputs")
    for tk in tkeys:
        _check_tensor_meta(w[tk], src_name, tk, max_elems=16_777_216)
    return w


def _load_step_witnesses(
    run_dir: Path, step: int, world_size: int, *, allow_trusted_symlink: bool = False
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for r in range(world_size):
        p = run_dir / f"witness_step{step}_rank{r}.pt"
        chunk = _safe_load_pt(p, allow_trusted_symlink=allow_trusted_symlink, max_bytes=_MAX_WITNESS_BYTES)
        if not isinstance(chunk, list) or len(chunk) > 64:
            raise CandidateArtifactError(f"{p.name}: expected list of witnesses (<= 64)")
        for item in chunk:
            items.append(_validate_witness_item(item, p.name))
    items.sort(key=lambda x: int(x["prompt_idx"]))
    return items


def _validate_state_dict(
    sd: Any,
    src_name: str,
    expected_keys: set[str] | None = None,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, torch.Tensor]:
    if not isinstance(sd, dict) or not sd:
        raise CandidateArtifactError(f"{src_name}: state dict must be a non-empty dict")
    if expected_keys is not None and set(sd.keys()) != expected_keys:
        raise CandidateArtifactError(
            f"{src_name}: key mismatch (missing={len(expected_keys - set(sd.keys()))}, extra={len(set(sd.keys()) - expected_keys)})"
        )
    if expected_shapes is not None and set(sd.keys()) != set(expected_shapes.keys()):
        raise CandidateArtifactError(f"{src_name}: key mismatch against expected shapes")
    for k, v in sd.items():
        if not isinstance(k, str):
            raise CandidateArtifactError(f"{src_name}: non-string state key {k!r}")
        wshape = expected_shapes[k] if expected_shapes is not None else None
        _check_tensor_meta(v, src_name, f"param {k!r}", want_dtype=torch.float32, want_shape=wshape)
    return sd


def _validate_optim_dict(
    od: Any,
    src_name: str,
    expected_keys: set[str] | None = None,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
    expected_step: float | None = None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(od, dict) or not od:
        raise CandidateArtifactError(f"{src_name}: optimizer dict must be a non-empty dict")
    if expected_keys is not None and set(od.keys()) != expected_keys:
        raise CandidateArtifactError(
            f"{src_name}: optim key mismatch (missing={len(expected_keys - set(od.keys()))}, extra={len(set(od.keys()) - expected_keys)})"
        )
    if expected_shapes is not None and set(od.keys()) != set(expected_shapes.keys()):
        raise CandidateArtifactError(f"{src_name}: optim key mismatch against expected shapes")
    for k, v in od.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            raise CandidateArtifactError(f"{src_name}: invalid optim entry {k!r}")
        if "exp_avg" not in v or "exp_avg_sq" not in v or "step" not in v:
            raise CandidateArtifactError(f"{src_name}: optim entry {k!r} missing step/exp_avg/exp_avg_sq")
        sv = _as_finite_float(v["step"], f"{src_name}:{k}.step")
        if expected_step is not None and not math.isclose(sv, expected_step, abs_tol=1e-6):
            raise CandidateArtifactError(f"{src_name}: optim {k}.step={sv} != expected {expected_step}")
        wshape = expected_shapes[k] if expected_shapes is not None else None
        _check_tensor_meta(v["exp_avg"], src_name, f"optim[{k}].exp_avg", want_dtype=torch.float32, want_shape=wshape)
        _check_tensor_meta(
            v["exp_avg_sq"], src_name, f"optim[{k}].exp_avg_sq", want_dtype=torch.float32, want_shape=wshape, non_negative=True
        )
    return od


def _reject_unsolicited_before_files(run_dir: Path, allowed_steps: set[int]) -> None:
    for entry in run_dir.iterdir():
        name = entry.name
        for pfx in ("state_step", "optim_step"):
            for sfx in ("_before.pt", "_before.safetensors"):
                if name.startswith(pfx) and name.endswith(sfx):
                    mid = name[len(pfx) : -len(sfx)]
                    if (not mid.isdigit()) or (int(mid) not in allowed_steps):
                        raise CandidateArtifactError(f"Unsolicited pre-step artifact present in candidate dir: {name}")


def _validate_summary_schema(summary: dict[str, Any], required_steps: list[int] | None = None) -> dict[int, dict[str, Any]]:
    if not isinstance(summary, dict):
        raise CandidateArtifactError("run_summary.json root must be dict")
    exp = summary.get("expected_steps")
    if type(exp) is not int or exp <= 0 or exp > 1000:
        raise CandidateArtifactError(f"run_summary.json invalid expected_steps={exp!r}")
    seen = summary.get("seen_steps")
    if not isinstance(seen, list) or not all(type(x) is int for x in seen):
        raise CandidateArtifactError("run_summary.json seen_steps must be list[int]")
    toe = summary.get("total_opt_events")
    if type(toe) is not int or toe < 0:
        raise CandidateArtifactError(f"run_summary.json invalid total_opt_events={toe!r}")
    _as_finite_float(summary.get("init_cross_rank_max_diff"), "init_cross_rank_max_diff")
    if not isinstance(summary.get("init_digest"), str) or len(summary["init_digest"]) != 64:
        raise CandidateArtifactError("run_summary.json missing valid 64-hex init_digest")
    steps_raw = summary.get("steps")
    if not isinstance(steps_raw, list):
        raise CandidateArtifactError("run_summary.json steps must be list")
    step_map: dict[int, dict[str, Any]] = {}
    for idx, sr in enumerate(steps_raw):
        if not isinstance(sr, dict):
            raise CandidateArtifactError(f"run_summary.json steps[{idx}] must be dict")
        st = sr.get("step")
        if type(st) is not int or st < 0:
            raise CandidateArtifactError(f"run_summary.json steps[{idx}] invalid step={st!r}")
        if st in step_map:
            raise CandidateArtifactError(f"run_summary.json duplicate step={st}")
        _as_finite_float(sr.get("duration_sec"), f"step[{st}].duration_sec")
        _as_finite_float(sr.get("loss"), f"step[{st}].loss")
        _as_finite_float(sr.get("grad_norm"), f"step[{st}].grad_norm")
        osc = sr.get("opt_step_count")
        if type(osc) is not int or osc < 0:
            raise CandidateArtifactError(f"step[{st}].opt_step_count invalid: {osc!r}")
        oevs = sr.get("opt_events")
        if not isinstance(oevs, list) or len(oevs) < osc:
            raise CandidateArtifactError(f"step[{st}].opt_events malformed")
        for ev in oevs:
            if not isinstance(ev, dict) or not isinstance(ev.get("param_groups"), list):
                raise CandidateArtifactError(f"step[{st}].opt_events entry missing param_groups list")
            for g in ev["param_groups"]:
                if not isinstance(g, dict):
                    raise CandidateArtifactError(f"step[{st}] param_group must be dict")
        step_map[st] = sr
    if required_steps:
        for st in required_steps:
            if st not in step_map:
                raise CandidateArtifactError(f"run_summary.json missing required step {st}")
    return step_map


def _check_precision_policy(summary: dict[str, Any], cfg: dict[str, Any], *, expected_mode: str) -> list[str]:
    errs: list[str] = []
    if summary.get("mode") != expected_mode:
        errs.append(f"summary mode {summary.get('mode')!r} != controller expected_mode {expected_mode!r}")
    pp = cfg.get("precision_policy") or {}
    allow_student = set(pp.get("allowed_student_param_dtypes", ["torch.float32"]))
    allow_frozen = set(pp.get("allowed_frozen_param_dtypes", ["torch.bfloat16", "torch.float32"]))
    allow_optim = set(pp.get("allowed_optim_moment_dtypes", ["torch.float32"]))
    disallow_buf = set(pp.get("disallowed_buffer_dtypes", []))
    is_fixture_mode = (expected_mode == "fixture_train")

    def check_set(got: Any, allowed: set[str], label: str, *, require_nonempty: bool = True) -> None:
        if not isinstance(got, list) or not all(isinstance(x, str) for x in got):
            errs.append(f"precision policy: missing/invalid {label}={got!r}")
            return
        if require_nonempty and not got:
            errs.append(f"precision policy: empty {label}")
            return
        bad = sorted(set(got) - allowed)
        if bad:
            errs.append(f"precision policy violation in {label}: disallowed dtype(s) {bad} (allowed: {sorted(allowed)})")

    def check_buf(got: Any, label: str) -> None:
        if got is None:
            return
        if not isinstance(got, list) or not all(isinstance(x, str) for x in got):
            errs.append(f"precision policy: invalid {label}={got!r}")
            return
        bad = sorted(set(got) & disallow_buf)
        if bad:
            errs.append(f"precision policy violation in {label}: disallowed large buffer dtype(s) {bad}")

    check_set(summary.get("init_student_param_dtypes"), allow_student, "init_student_param_dtypes")
    check_buf(summary.get("init_student_buffer_dtypes"), "init_student_buffer_dtypes")
    if not is_fixture_mode:
        if summary.get("teacher_registered") is not True:
            errs.append("precision policy: on_init_complete must register teacher=pipe.dit_teacher")
        else:
            check_set(summary.get("init_teacher_param_dtypes"), allow_frozen, "init_teacher_param_dtypes")
            check_buf(summary.get("init_teacher_buffer_dtypes"), "init_teacher_buffer_dtypes")
        if summary.get("text_encoder_registered") is not True:
            errs.append("precision policy: on_init_complete must register text_encoder=pipe.text_encoder_qwen3")
        else:
            check_set(summary.get("init_text_encoder_param_dtypes"), allow_frozen, "init_text_encoder_param_dtypes")
            check_buf(summary.get("init_text_encoder_buffer_dtypes"), "init_text_encoder_buffer_dtypes")

    for sr in summary.get("steps", []):
        st = sr["step"]
        check_set(sr.get("student_param_dtypes"), allow_student, f"step {st} student_param_dtypes")
        check_buf(sr.get("student_buffer_dtypes"), f"step {st} student_buffer_dtypes")
        check_set(sr.get("optim_moment_dtypes"), allow_optim, f"step {st} optim_moment_dtypes")
        check_set(sr.get("witness_dtypes"), allow_frozen, f"step {st} witness_dtypes")
        if not is_fixture_mode:
            check_set(sr.get("teacher_param_dtypes"), allow_frozen, f"step {st} teacher_param_dtypes")
            check_buf(sr.get("teacher_buffer_dtypes"), f"step {st} teacher_buffer_dtypes")
            check_set(sr.get("text_encoder_param_dtypes"), allow_frozen, f"step {st} text_encoder_param_dtypes")
            check_buf(sr.get("text_encoder_buffer_dtypes"), f"step {st} text_encoder_buffer_dtypes")
    return errs


def _check_exact_optimizer(summary: dict[str, Any], exact_opt: dict[str, Any], max_cr_diff: float) -> list[str]:
    errs: list[str] = []
    expected_steps = int(summary["expected_steps"])
    if summary.get("seen_steps") != list(range(expected_steps)):
        errs.append(f"seen_steps={summary.get('seen_steps')} != expected 0..{expected_steps - 1}")
    if int(summary.get("total_opt_events", -1)) != expected_steps:
        errs.append(f"total_opt_events={summary.get('total_opt_events')} != {expected_steps}")
    init_cr = float(summary["init_cross_rank_max_diff"])
    if init_cr > max_cr_diff:
        errs.append(f"init cross-rank param max diff {init_cr:.3e} > {max_cr_diff:.3e}")

    want_lr = float(exact_opt["lr"])
    want_b1, want_b2 = float(exact_opt["betas"][0]), float(exact_opt["betas"][1])
    want_eps = float(exact_opt["eps"])
    want_wd = float(exact_opt["weight_decay"])

    for sr in summary.get("steps", []):
        st = sr["step"]
        if sr.get("opt_step_count") != 1:
            errs.append(f"step {st}: opt_step_count={sr.get('opt_step_count')} != 1")
            continue
        ev = sr["opt_events"][0]
        if "AdamW" not in str(ev.get("cls", "")):
            errs.append(f"step {st}: optimizer class {ev.get('cls')!r} is not AdamW")
        groups = ev.get("param_groups") or []
        if not groups:
            errs.append(f"step {st}: optimizer has empty param_groups")
            continue
        for gi, g in enumerate(groups):
            if int(g.get("num_params", 0)) <= 0:
                continue
            lr = g.get("lr")
            if lr is None or not math.isclose(float(lr), want_lr, rel_tol=1e-6, abs_tol=1e-12):
                errs.append(f"step {st} group {gi}: lr={lr} != {want_lr}")
            betas = g.get("betas")
            if (
                not isinstance(betas, list)
                or len(betas) != 2
                or not math.isclose(float(betas[0]), want_b1, rel_tol=1e-6, abs_tol=1e-9)
                or not math.isclose(float(betas[1]), want_b2, rel_tol=1e-6, abs_tol=1e-9)
            ):
                errs.append(f"step {st} group {gi}: betas={betas} != [{want_b1}, {want_b2}]")
            eps = g.get("eps")
            if eps is None or not math.isclose(float(eps), want_eps, rel_tol=1e-6, abs_tol=1e-15):
                errs.append(f"step {st} group {gi}: eps={eps} != {want_eps}")
            wd = g.get("weight_decay")
            if wd is None or not math.isclose(float(wd), want_wd, rel_tol=1e-6, abs_tol=1e-12):
                errs.append(f"step {st} group {gi}: weight_decay={wd} != {want_wd}")
        cr = sr.get("cross_rank_param_max_diff")
        if cr is not None:
            crf = _as_finite_float(cr, f"step[{st}].cross_rank_param_max_diff")
            if crf > max_cr_diff:
                errs.append(f"step {st}: cross-rank param max diff {crf:.3e} > {max_cr_diff:.3e}")
    return errs


def _compare_bitwise(
    run_dir: Path,
    ref_dir: Path,
    steps: list[int],
    world_size: int,
    *,
    digest_only: bool = False,
    require_witnesses: bool = True,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
    required_optim_steps: set[int] | None = None,
) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    req_opt = required_optim_steps if required_optim_steps is not None else set()
    s_run = _safe_read_json(run_dir / "run_summary.json")
    s_ref = _safe_read_json(ref_dir / "run_summary.json", allow_trusted_symlink=True)
    if s_run.get("init_digest") != s_ref.get("init_digest"):
        diffs.append(f"init_digest mismatch: {s_run.get('init_digest')} != {s_ref.get('init_digest')}")
    rm_run = _validate_summary_schema(s_run, steps)
    rm_ref = _validate_summary_schema(s_ref, steps)
    if expected_shapes is None and isinstance(s_ref.get("init_param_shapes"), dict):
        expected_shapes = {str(k): tuple(int(x) for x in v) for k, v in s_ref["init_param_shapes"].items()}
    for st in steps:
        sr, sf = rm_run[st], rm_ref[st]
        if not sr.get("state_digest") or sr.get("state_digest") != sf.get("state_digest"):
            diffs.append(f"step {st}: state_digest mismatch")
        need_opt = bool(sf.get("optim_digest")) or (st in req_opt)
        if need_opt:
            if not sf.get("optim_digest"):
                diffs.append(f"step {st}: reference summary missing required optim_digest")
            elif sr.get("optim_digest") != sf.get("optim_digest"):
                diffs.append(f"step {st}: optim_digest mismatch")
        if float(sr["loss"]) != float(sf["loss"]):
            diffs.append(f"step {st}: loss {sr['loss']} != {sf['loss']}")
        if float(sr["grad_norm"]) != float(sf["grad_norm"]):
            diffs.append(f"step {st}: grad_norm {sr['grad_norm']} != {sf['grad_norm']}")
        if diffs:
            return False, diffs
        if not digest_only:
            if expected_shapes is None:
                raise CandidateArtifactError("Reference run_summary.json missing init_param_shapes for N0 check")
            # Never grant Tier N0 from JSON claims alone; header-verify & stream-hash actual safetensors files as root.
            actual_sd_sha = _stream_state_sha256(run_dir / f"state_step{st}_after.safetensors", expected_shapes)
            if actual_sd_sha != sf.get("state_digest"):
                diffs.append(f"step {st}: actual state_step{st}_after.safetensors sha256 != ref digest")
                return False, diffs
            if need_opt:
                actual_od_sha = _stream_optim_sha256(
                    run_dir / f"optim_step{st}_after.safetensors", expected_shapes, expected_step=float(st + 1)
                )
                if actual_od_sha != sf.get("optim_digest"):
                    diffs.append(f"step {st}: actual optim_step{st}_after.safetensors sha256 != ref digest")
                    return False, diffs
        if require_witnesses:
            wr = _load_step_witnesses(run_dir, st, world_size)
            wf = _load_step_witnesses(ref_dir, st, world_size, allow_trusted_symlink=True)
            if len(wr) != len(wf):
                diffs.append(f"step {st}: witness count {len(wr)} != {len(wf)}")
                return False, diffs
            for a, b in zip(wr, wf):
                if (a["prompt_idx"], a["prompt"], a["height"], a["width"], a["distill_indices"]) != (
                    b["prompt_idx"],
                    b["prompt"],
                    b["height"],
                    b["width"],
                    b["distill_indices"],
                ):
                    diffs.append(f"step {st}: witness metadata mismatch for prompt_idx={a['prompt_idx']}")
                    return False, diffs
                for tk in (
                    "initial_noise",
                    "prompt_embeds",
                    "neg_prompt_embeds",
                    "student_latents",
                    "student_rollout_velocities",
                    "teacher_outputs",
                    "student_outputs",
                ):
                    ta, tb = a[tk], b[tk]
                    if ta.shape != tb.shape or ta.dtype != tb.dtype or not torch.equal(ta, tb):
                        diffs.append(f"step {st} prompt {a['prompt_idx']}: {tk} differs bitwise")
                        return False, diffs
    return len(diffs) == 0, diffs


def _rel_l2_and_cos(cand: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    c = cand.detach().to(dtype=torch.float64).reshape(-1)
    r = ref.detach().to(dtype=torch.float64).reshape(-1)
    diff_n = float(torch.linalg.vector_norm(c - r).item())
    c_n = float(torch.linalg.vector_norm(c).item())
    r_n = float(torch.linalg.vector_norm(r).item())
    denom = max(r_n, 1e-12)
    rel = diff_n / denom
    cos = float(torch.dot(c, r).item() / max(c_n * r_n, 1e-24)) if (c_n > 0 and r_n > 0) else 1.0
    return rel, cos


def _block_group(param_name: str) -> str:
    parts = param_name.split(".")
    if len(parts) >= 2 and parts[0] in ("transformer_blocks", "single_transformer_blocks") and parts[1].isdigit():
        return f"{parts[0]}.{parts[1]}"
    return "other"


def _make_ids(height: int, width: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    text_ids = torch.zeros((1, seq_len, 4), dtype=torch.long, device=device)
    text_ids[0, :, 3] = torch.arange(seq_len, device=device)
    image_ids = torch.cartesian_prod(
        torch.arange(1),
        torch.arange(height // 16),
        torch.arange(width // 16),
        torch.arange(1),
    ).unsqueeze(0).to(device=device)
    return text_ids, image_ids


def _load_frozen_qwen3_embeds(
    model_dir: Path, prompts_needed: list[str], max_seq_len: int, device: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Encode unique raw prompts and empty negative prompt on cuda:0 via reference Qwen3-4B."""
    te_shards = [
        str(model_dir / "text_encoder/model-00001-of-00002.safetensors"),
        str(model_dir / "text_encoder/model-00002-of-00002.safetensors"),
    ]
    tok_path = str(model_dir / "tokenizer")
    pipe = Flux2ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=te_shards, skip_download=True)],
        tokenizer_config=ModelConfig(path=tok_path, skip_download=True),
    )
    te = pipe.text_encoder_qwen3
    tok = pipe.tokenizer
    assert te is not None and tok is not None
    te.eval().requires_grad_(False)
    unit = Flux2Unit_Qwen3PromptEmbedder()
    pos_map: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        neg_emb, _ = unit.encode_prompt(te, tok, "", dtype=torch.bfloat16, device=device, max_sequence_length=max_seq_len)
        neg_cpu = neg_emb.detach().cpu().contiguous()
        for txt in prompts_needed:
            emb, _ = unit.encode_prompt(te, tok, txt, dtype=torch.bfloat16, device=device, max_sequence_length=max_seq_len)
            pos_map[txt] = emb.detach().cpu().contiguous()
    del unit, te, tok, pipe
    gc.collect()
    torch.cuda.empty_cache()
    return pos_map, neg_cpu


def _load_base_dit_and_fp32_sd(model_dir: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    dit_path = str(model_dir / "transformer/diffusion_pytorch_model.safetensors")
    pipe = Flux2ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cpu",
        model_configs=[ModelConfig(path=dit_path, skip_download=True)],
        tokenizer_config=None,
    )
    dit = pipe.dit
    assert dit is not None
    base_sd = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in dit.state_dict().items()}
    dit = dit.to(device=device, dtype=torch.bfloat16)
    dit.eval()
    del pipe
    return dit, base_sd


def _load_sd_into_dit_bf16(dit: torch.nn.Module, sd_fp32: dict[str, torch.Tensor], device: torch.device) -> None:
    with torch.no_grad():
        for name, param in dit.named_parameters():
            param.copy_(sd_fp32[name].to(device=device, dtype=torch.bfloat16))
        for name, buf in dit.named_buffers():
            if name in sd_fp32:
                buf.copy_(sd_fp32[name].to(device=device, dtype=buf.dtype))


def _configure_deterministic_oracle() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _compute_teacher_target(
    dit: torch.nn.Module,
    latents_bf16: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    text_ids: torch.Tensor,
    image_ids: torch.Tensor,
    aligned_sigmas: torch.Tensor,
    aligned_timesteps: torch.Tensor,
    target_sigma: torch.Tensor,
    cfg_scale: float,
    embedded_guidance: float,
    device: torch.device,
) -> torch.Tensor:
    sample = latents_bf16
    last_pred = None
    n_sub = len(aligned_timesteps)
    with torch.no_grad():
        for pi in range(n_sub):
            t_tensor = aligned_timesteps[pi].unsqueeze(0).to(dtype=torch.bfloat16, device=device)
            pred_pos = model_fn_flux2(
                dit=dit,
                latents=sample,
                timestep=t_tensor,
                embedded_guidance=embedded_guidance,
                prompt_embeds=pos_emb,
                text_ids=text_ids,
                image_ids=image_ids,
                use_gradient_checkpointing=False,
            )
            if cfg_scale != 1.0:
                pred_neg = model_fn_flux2(
                    dit=dit,
                    latents=sample,
                    timestep=t_tensor,
                    embedded_guidance=embedded_guidance,
                    prompt_embeds=neg_emb,
                    text_ids=text_ids,
                    image_ids=image_ids,
                    use_gradient_checkpointing=False,
                )
                pred = pred_neg + cfg_scale * (pred_pos - pred_neg)
            else:
                pred = pred_pos
            last_pred = pred
            sigma = aligned_sigmas[pi]
            sigma_next = aligned_sigmas[pi + 1] if (pi + 1) < n_sub else 0
            sample = sample + pred * (sigma_next - sigma)
    assert last_pred is not None
    return (sample + target_sigma * last_pred - latents_bf16) / (target_sigma - aligned_sigmas[0])


def _adamw_step_and_compare(
    *,
    w_before: dict[str, torch.Tensor],
    grads_fp32_gpu: dict[str, torch.Tensor],
    opt_before: dict[str, dict[str, Any]],
    cand_after_path: Path,
    cand_optim_after_path: Path | None,
    step_idx: int,
    exact_opt: dict[str, Any],
    max_grad_norm: float,
    thr: dict[str, Any],
    device: torch.device,
    keep_new_opt: bool,
) -> tuple[dict[str, Any], list[str], dict[str, dict[str, Any]]]:
    """Run exact tensor-by-tensor fp32 decoupled AdamW on GPU and compare against candidate dumps."""
    lr = float(exact_opt["lr"])
    b1, b2 = float(exact_opt["betas"][0]), float(exact_opt["betas"][1])
    eps = float(exact_opt["eps"])
    wd = float(exact_opt["weight_decay"])
    next_step = float(step_idx + 1)
    bc1 = 1.0 - (b1 ** next_step)
    bc2 = 1.0 - (b2 ** next_step)
    step_size = lr / bc1

    keys = sorted(w_before.keys())
    key_set = set(keys)
    expected_shapes = {k: tuple(w_before[k].shape) for k in keys}
    gn_sq = 0.0
    for k in keys:
        g = grads_fp32_gpu[k]
        gn_sq += float(torch.sum(g.to(torch.float64) * g.to(torch.float64)).item())
    ref_grad_norm = math.sqrt(gn_sq) if math.isfinite(gn_sq) and gn_sq >= 0.0 else float("nan")
    clip_coef = min(1.0, float(max_grad_norm) / (ref_grad_norm + 1e-6))

    state_fh = _open_state_safetensors_verified(cand_after_path, expected_shapes)
    opt_fh = None
    opt_steps_map: dict[str, Any] = {}
    if cand_optim_after_path is not None:
        opt_fh, opt_steps_map = _open_optim_safetensors_verified(cand_optim_after_path, expected_shapes, next_step)

    dw_dot = 0.0
    dw_c2 = 0.0
    dw_r2 = 0.0
    dw_d2 = 0.0
    blk_acc: dict[str, list[float]] = {}

    m_dot = m_c2 = m_r2 = m_d2 = 0.0
    v_dot = v_c2 = v_r2 = v_d2 = 0.0
    opt_step_errs: list[str] = []
    new_opt: dict[str, dict[str, Any]] = {}

    with ExitStack() as stack, torch.no_grad():
        stack.enter_context(state_fh)
        if opt_fh is not None:
            stack.enter_context(opt_fh)
        if True:
            for k in keys:
                wb = w_before[k].to(device=device, dtype=torch.float32)
                g = grads_fp32_gpu.pop(k).to(device=device, dtype=torch.float32)
                if clip_coef < 1.0:
                    g.mul_(clip_coef)
                prev_entry = opt_before.get(k)
                if prev_entry is not None:
                    m = prev_entry["exp_avg"].to(device=device, dtype=torch.float32)
                    v = prev_entry["exp_avg_sq"].to(device=device, dtype=torch.float32)
                else:
                    m = torch.zeros_like(wb)
                    v = torch.zeros_like(wb)

                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                w_ref = wb * (1.0 - lr * wd) - step_size * (m / denom)

                wc_cpu = state_fh.get_tensor(k)
                wc = wc_cpu.to(device=device, dtype=torch.float32, non_blocking=False)
                if not bool(torch.isfinite(wc).all().item()):
                    raise CandidateArtifactError(f"{cand_after_path.name}: param {k!r} contains NaN/Inf")
                dr = (w_ref - wb).to(torch.float64)
                dc = (wc - wb).to(torch.float64)
                dd = dc - dr
                p_dot = float(torch.sum(dc * dr).item())
                p_c2 = float(torch.sum(dc * dc).item())
                p_r2 = float(torch.sum(dr * dr).item())
                p_d2 = float(torch.sum(dd * dd).item())
                dw_dot += p_dot
                dw_c2 += p_c2
                dw_r2 += p_r2
                dw_d2 += p_d2
                bg = _block_group(k)
                ba = blk_acc.setdefault(bg, [0.0, 0.0, 0.0])
                ba[0] += p_dot
                ba[1] += p_c2
                ba[2] += p_r2

                if opt_fh is not None:
                    c_step = _as_finite_float(opt_steps_map.get(k), f"optim[{k}].step")
                    if not math.isclose(c_step, next_step, abs_tol=1e-6) and len(opt_step_errs) < 5:
                        opt_step_errs.append(f"{k}:step={c_step}!={next_step}")
                    mc = opt_fh.get_tensor(f"m::{k}").to(device=device, dtype=torch.float64)
                    if not bool(torch.isfinite(mc).all().item()):
                        raise CandidateArtifactError(f"{cand_optim_after_path.name}: optim[{k}].exp_avg contains NaN/Inf")  # type: ignore[union-attr]
                    mr = m.to(torch.float64)
                    m_dot += float(torch.sum(mc * mr).item())
                    m_c2 += float(torch.sum(mc * mc).item())
                    m_r2 += float(torch.sum(mr * mr).item())
                    m_d2 += float(torch.sum((mc - mr) ** 2).item())

                    vc = opt_fh.get_tensor(f"v::{k}").to(device=device, dtype=torch.float64)
                    if not bool(torch.isfinite(vc).all().item()) or bool((vc < 0).any().item()):
                        raise CandidateArtifactError(f"{cand_optim_after_path.name}: optim[{k}].exp_avg_sq invalid/negative")  # type: ignore[union-attr]
                    vr = v.to(torch.float64)
                    v_dot += float(torch.sum(vc * vr).item())
                    v_c2 += float(torch.sum(vc * vc).item())
                    v_r2 += float(torch.sum(vr * vr).item())
                    v_d2 += float(torch.sum((vc - vr) ** 2).item())
                    del mc, vc

                if keep_new_opt:
                    new_opt[k] = {
                        "step": next_step,
                        "exp_avg": m.detach().cpu().contiguous(),
                        "exp_avg_sq": v.detach().cpu().contiguous(),
                    }
                del wb, g, m, v, denom, w_ref, wc, wc_cpu
        if False:
            pass

    dw_cn = math.sqrt(dw_c2)
    dw_rn = math.sqrt(dw_r2)
    dw_cos = dw_dot / max(dw_cn * dw_rn, 1e-24)
    dw_norm_rel = abs(dw_cn - dw_rn) / max(dw_rn, 1e-12)
    dw_rel_l2 = math.sqrt(dw_d2) / max(dw_rn, 1e-12)

    worst_blk_cos = 1.0
    worst_blk_cos_name = ""
    worst_blk_nrel = 0.0
    worst_blk_nrel_name = ""
    for bg, (bd, bc, br) in sorted(blk_acc.items()):
        bcn = math.sqrt(bc)
        brn = math.sqrt(br)
        if brn < 1e-10:
            continue
        bcos = bd / max(bcn * brn, 1e-24)
        bnrel = abs(bcn - brn) / max(brn, 1e-12)
        if bcos < worst_blk_cos:
            worst_blk_cos = bcos
            worst_blk_cos_name = bg
        if bnrel > worst_blk_nrel:
            worst_blk_nrel = bnrel
            worst_blk_nrel_name = bg

    metrics: dict[str, Any] = {
        "ref_grad_norm": ref_grad_norm,
        "update_cand_norm": dw_cn,
        "update_ref_norm": dw_rn,
        "update_cosine": dw_cos,
        "update_norm_rel_diff": dw_norm_rel,
        "update_rel_l2": dw_rel_l2,
        "worst_block_cosine": worst_blk_cos,
        "worst_block_cosine_name": worst_blk_cos_name,
        "worst_block_norm_rel_diff": worst_blk_nrel,
        "worst_block_norm_rel_name": worst_blk_nrel_name,
    }
    fails: list[str] = []
    if not math.isfinite(ref_grad_norm):
        fails.append(f"step {step_idx}: non-finite ref_grad_norm={ref_grad_norm!r}")
    _check_ge(dw_cos, float(thr["train_update_cosine_min"]), f"step {step_idx}: update_cosine", fails)
    _check_le(dw_norm_rel, float(thr["train_update_norm_rel_max"]), f"step {step_idx}: update_norm_rel_diff", fails)
    _check_le(dw_rel_l2, float(thr["train_update_rel_l2_max"]), f"step {step_idx}: update_rel_l2", fails)
    _check_ge(worst_blk_cos, float(thr["train_block_cosine_min"]), f"step {step_idx}: worst_block_cosine ({worst_blk_cos_name})", fails)
    _check_le(worst_blk_nrel, float(thr["train_block_norm_rel_max"]), f"step {step_idx}: worst_block_norm_rel_diff ({worst_blk_nrel_name})", fails)

    if cand_optim_after_path is not None:
        m_cn, m_rn = math.sqrt(m_c2), math.sqrt(m_r2)
        v_cn, v_rn = math.sqrt(v_c2), math.sqrt(v_r2)
        m_cos = m_dot / max(m_cn * m_rn, 1e-24)
        m_nrel = abs(m_cn - m_rn) / max(m_rn, 1e-12)
        m_rl2 = math.sqrt(m_d2) / max(m_rn, 1e-12)
        v_cos = v_dot / max(v_cn * v_rn, 1e-24)
        v_nrel = abs(v_cn - v_rn) / max(v_rn, 1e-12)
        v_rl2 = math.sqrt(v_d2) / max(v_rn, 1e-12)
        metrics.update(
            {
                "adam_m_cosine": m_cos,
                "adam_m_norm_rel_diff": m_nrel,
                "adam_m_rel_l2": m_rl2,
                "adam_v_cosine": v_cos,
                "adam_v_norm_rel_diff": v_nrel,
                "adam_v_rel_l2": v_rl2,
            }
        )
        if opt_step_errs:
            fails.append(f"step {step_idx}: adam step mismatch {opt_step_errs}")
        _check_ge(m_cos, float(thr["train_adam_m_cosine_min"]), f"step {step_idx}: adam_m_cosine", fails)
        _check_le(m_nrel, float(thr["train_adam_m_norm_rel_max"]), f"step {step_idx}: adam_m_norm_rel_diff", fails)
        _check_ge(v_cos, float(thr["train_adam_v_cosine_min"]), f"step {step_idx}: adam_v_cosine", fails)
        _check_le(v_nrel, float(thr["train_adam_v_norm_rel_max"]), f"step {step_idx}: adam_v_norm_rel_diff", fails)
        _check_le(v_rl2, float(thr["train_adam_v_rel_l2_max"]), f"step {step_idx}: adam_v_rel_l2", fails)

    return metrics, fails, new_opt


def _l2_sd_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    s = 0.0
    for k in a:
        d = a[k].to(torch.float64) - b[k].to(torch.float64)
        s += float(torch.sum(d * d).item())
    return math.sqrt(s)


def _select_freshness_samples(witnesses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_res: dict[tuple[int, int], dict[str, Any]] = {}
    for w in witnesses:
        key = (int(w["height"]), int(w["width"]))
        if key not in by_res:
            by_res[key] = w
    return [by_res[k] for k in sorted(by_res.keys(), reverse=True)]


def _eval_probe_rel_l2(
    dit: torch.nn.Module,
    probes: list[dict[str, Any]],
    pos_map: dict[str, torch.Tensor],
    student_timesteps: torch.Tensor,
    embedded_guidance: float,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, float]:
    errs: dict[str, float] = {}
    with torch.no_grad():
        for w in probes:
            h, wd = int(w["height"]), int(w["width"])
            tag = f"{h}x{wd}:p{w['prompt_idx']}"
            text_ids, image_ids = _make_ids(h, wd, max_seq_len, device)
            pos_emb = pos_map[w["prompt"]].to(device=device, dtype=torch.bfloat16)
            d_idx = w["distill_indices"]
            s_lat = w["student_latents"]
            s_vel = w["student_rollout_velocities"]
            num_sq = 0.0
            den_sq = 0.0
            for k in range(s_vel.shape[0]):
                t_tensor = student_timesteps[k].unsqueeze(0).to(dtype=torch.bfloat16, device=device)
                z_k = s_lat[k : k + 1].to(device=device, dtype=torch.bfloat16)
                v_pred = model_fn_flux2(
                    dit=dit,
                    latents=z_k,
                    timestep=t_tensor,
                    embedded_guidance=embedded_guidance,
                    prompt_embeds=pos_emb,
                    text_ids=text_ids,
                    image_ids=image_ids,
                    use_gradient_checkpointing=False,
                ).to(torch.float64)
                v_cand = s_vel[k : k + 1].to(device=device, dtype=torch.float64)
                num_sq += float(torch.sum((v_cand - v_pred) ** 2).item())
                den_sq += float(torch.sum(v_pred ** 2).item())
            errs[tag] = math.sqrt(num_sq) / max(math.sqrt(den_sq), 1e-12)
    return errs


def audit_full(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve() if args.ref_dir else None
    data_json = Path(args.data_json).resolve()
    steps = [int(x.strip()) for x in args.steps.split(",") if x.strip()]
    steps.sort()
    world_size = int(cfg["world_size"])
    ta = cfg["train_args"]
    thr = cfg["thresholds"]
    exact_opt = cfg["exact_optimizer"]

    summary = _safe_read_json(run_dir / "run_summary.json")
    step_map = _validate_summary_schema(summary, required_steps=steps)
    expected_mode = str(args.expected_mode or "record")
    if expected_mode not in ("record", "timing"):
        raise CandidateArtifactError(f"Invalid --expected-mode {expected_mode!r} for full audit")
    failures: list[str] = []
    failures.extend(_check_precision_policy(summary, cfg, expected_mode=expected_mode))
    failures.extend(_check_exact_optimizer(summary, exact_opt, float(thr["cross_rank_param_max_diff"])))

    init_ref_path = None
    if ref_dir is not None and (ref_dir / "run_summary.json").is_file():
        init_ref_path = ref_dir / "run_summary.json"
    elif args.init_digest_from:
        init_ref_path = Path(args.init_digest_from).resolve()
    expected_init_digest = None
    if init_ref_path is not None:
        ref_sum = _safe_read_json(init_ref_path, allow_trusted_symlink=True)
        expected_init_digest = ref_sum.get("init_digest")
        if summary["init_digest"] != expected_init_digest:
            failures.append(f"init_digest mismatch: {summary['init_digest']} != {expected_init_digest}")

    if failures:
        return {"passed": False, "measured_tier": None, "verdict": "incorrect", "failures": failures}

    if getattr(args, "strict_contiguous", False):
        if steps != list(range(len(steps))):
            raise CandidateArtifactError(f"--strict-contiguous requires steps 0..N-1, got {steps}")
        allowed_before: set[int] = set()
    else:
        allowed_before = {s for s in steps if s > 0 and (s - 1) not in steps}
    _reject_unsolicited_before_files(run_dir, allowed_before)

    # Tier N0 bitwise fast-path when reference directory is provided (always re-hashes candidate files!).
    bw_diffs: list[str] = []
    if ref_dir is not None:
        is_bw, bw_diffs = _compare_bitwise(
            run_dir,
            ref_dir,
            steps,
            world_size,
            digest_only=False,
            require_witnesses=True,
            required_optim_steps={steps[-1]} if steps else set(),
        )
        if is_bw:
            return {
                "passed": True,
                "measured_tier": "N0",
                "verdict": "bitwise",
                "bitwise": True,
                "steps": steps,
                "failures": [],
            }

    prompts_all = json.loads(data_json.read_text(encoding="utf-8"))
    global_bs = int(ta["global_batch_size"])
    seed = int(ta["seed"])
    max_seq_len = int(ta["max_sequence_length"])
    emb_guidance = float(ta["embedded_guidance"])
    teacher_sigmas = parse_float_list(ta["opd_teacher_sigmas"])
    teacher_timesteps = parse_float_list(ta["opd_teacher_timesteps"])
    student_sigmas = parse_float_list(ta["opd_student_sigmas"])
    student_timesteps = parse_float_list(ta["opd_student_timesteps"])
    teacher_cfg = float(ta["opd_teacher_cfg"])
    num_distill = int(ta["opd_num_distill_steps"])
    min_distill = int(ta["opd_min_distill_idx"])
    align_zero = bool(ta.get("opd_align_at_sigma_zero", False))
    n_student = len(student_sigmas)

    # Validate witness structure, dataset prompt binding, and bitwise logical RNG across all audited steps.
    step_witnesses: dict[int, list[dict[str, Any]]] = {}
    unique_prompts: list[str] = []
    seen_prompt_set: set[str] = set()
    for st in steps:
        exp_items = get_step_batch(prompts_all, st, global_bs)
        exp_by_id = {int(it["prompt_idx"]): it for it in exp_items}
        wlist = _load_step_witnesses(run_dir, st, world_size)
        got_ids = [int(w["prompt_idx"]) for w in wlist]
        if sorted(got_ids) != sorted(exp_by_id.keys()):
            failures.append(f"step {st}: prompt_idx multiset {sorted(got_ids)} != expected {sorted(exp_by_id.keys())}")
            continue
        for w in wlist:
            pid = int(w["prompt_idx"])
            exp = exp_by_id[pid]
            h, wd = int(exp["height"]), int(exp["width"])
            if w["prompt"] != str(exp["prompt"]):
                failures.append(f"step {st} prompt {pid}: raw prompt text mismatch")
            if (w["height"], w["width"]) != (h, wd):
                failures.append(f"step {st} prompt {pid}: resolution {(w['height'], w['width'])} != {(h, wd)}")
            exp_didx = sample_distill_indices(seed, st, pid, n_student, num_distill, min_distill)
            if list(w["distill_indices"]) != exp_didx:
                failures.append(f"step {st} prompt {pid}: distill_indices {w['distill_indices']} != {exp_didx}")
                continue
            exp_noise = sample_initial_noise(seed, st, pid, h, wd, dtype=torch.bfloat16)
            if w["initial_noise"].shape != exp_noise.shape or not torch.equal(w["initial_noise"].to(torch.bfloat16), exp_noise):
                failures.append(f"step {st} prompt {pid}: initial_noise differs bitwise from logical RNG")
            n_tok = (h // 16) * (wd // 16)
            max_idx = max(exp_didx)
            if tuple(w["prompt_embeds"].shape) != (1, max_seq_len, 7680):
                failures.append(f"step {st} prompt {pid}: prompt_embeds shape {tuple(w['prompt_embeds'].shape)}")
            if tuple(w["neg_prompt_embeds"].shape) != (1, max_seq_len, 7680):
                failures.append(f"step {st} prompt {pid}: neg_prompt_embeds shape {tuple(w['neg_prompt_embeds'].shape)}")
            if tuple(w["student_latents"].shape) != (max_idx + 1, n_tok, 128):
                failures.append(f"step {st} prompt {pid}: student_latents shape {tuple(w['student_latents'].shape)} != {(max_idx + 1, n_tok, 128)}")
            elif not torch.equal(w["student_latents"][0:1].to(torch.bfloat16), exp_noise):
                failures.append(f"step {st} prompt {pid}: student_latents[0] != initial_noise")
            if tuple(w["student_rollout_velocities"].shape) != (max_idx, n_tok, 128):
                failures.append(f"step {st} prompt {pid}: student_rollout_velocities shape {tuple(w['student_rollout_velocities'].shape)}")
            if tuple(w["teacher_outputs"].shape) != (num_distill, n_tok, 128):
                failures.append(f"step {st} prompt {pid}: teacher_outputs shape {tuple(w['teacher_outputs'].shape)}")
            if tuple(w["student_outputs"].shape) != (num_distill, n_tok, 128):
                failures.append(f"step {st} prompt {pid}: student_outputs shape {tuple(w['student_outputs'].shape)}")
            if w["prompt"] not in seen_prompt_set:
                seen_prompt_set.add(w["prompt"])
                unique_prompts.append(w["prompt"])
        step_witnesses[st] = wlist

    if failures:
        return {"passed": False, "measured_tier": None, "verdict": "incorrect", "bitwise_diffs": bw_diffs[:5], "failures": failures}

    device = torch.device("cuda:0")
    model_dir = Path(_expand(cfg["assets"]["model_dir"]))
    _configure_deterministic_oracle()

    # Phase A: Independent online Qwen3-4B text-encoder replay on frozen raw captions.
    pos_map, neg_ref = _load_frozen_qwen3_embeds(model_dir, unique_prompts, max_seq_len, device)
    max_pe_rel = 0.0
    min_pe_cos = 1.0
    max_ne_rel = 0.0
    for st in steps:
        for w in step_witnesses[st]:
            pe_rel, pe_cos = _rel_l2_and_cos(w["prompt_embeds"], pos_map[w["prompt"]])
            ne_rel, _ = _rel_l2_and_cos(w["neg_prompt_embeds"], neg_ref)
            max_pe_rel = max(max_pe_rel, pe_rel)
            min_pe_cos = min(min_pe_cos, pe_cos)
            max_ne_rel = max(max_ne_rel, ne_rel)
            _check_le(pe_rel, float(thr["prompt_embed_rel_l2_max"]), f"step {st} prompt {w['prompt_idx']}: prompt_embed_rel_l2", failures)
            _check_ge(pe_cos, float(thr["prompt_embed_cosine_min"]), f"step {st} prompt {w['prompt_idx']}: prompt_embed_cosine", failures)
            _check_le(ne_rel, float(thr["neg_prompt_embed_rel_l2_max"]), f"step {st} prompt {w['prompt_idx']}: neg_prompt_embed_rel_l2", failures)

    if failures:
        return {
            "passed": False,
            "measured_tier": None,
            "verdict": "incorrect",
            "prompt_embed_metrics": {"max_rel_l2": max_pe_rel, "min_cosine": min_pe_cos, "neg_max_rel_l2": max_ne_rel},
            "failures": failures[:20],
        }

    # Phase B: Load base Flux2DiT and verify init_digest against frozen safetensors.
    dit, base_sd = _load_base_dit_and_fp32_sd(model_dir, device)
    base_digest = _state_dict_sha256(base_sd)
    if summary["init_digest"] != base_digest:
        failures.append(f"init_digest {summary['init_digest']} != frozen safetensors digest {base_digest}")
        return {"passed": False, "measured_tier": None, "verdict": "incorrect", "failures": failures}
    key_set = set(base_sd.keys())
    expected_shapes = {k: tuple(base_sd[k].shape) for k in base_sd}

    # Phase B1: Frozen teacher CFG=4.0 multi-step align_sigmas ODE replay + W_init freshness probes.
    neg_gpu = neg_ref.to(device=device, dtype=torch.bfloat16)
    ref_teacher_targets: dict[tuple[int, int, int], torch.Tensor] = {}
    init_probe_errs: dict[int, dict[str, float]] = {}
    t_rels_by_step: dict[int, list[float]] = {st: [] for st in steps}
    t_min_cos_by_step: dict[int, float] = {st: 1.0 for st in steps}

    for st in steps:
        for w in step_witnesses[st]:
            pid = int(w["prompt_idx"])
            h, wd = int(w["height"]), int(w["width"])
            text_ids, image_ids = _make_ids(h, wd, max_seq_len, device)
            pos_gpu = pos_map[w["prompt"]].to(device=device, dtype=torch.bfloat16)
            for d_pos, idx in enumerate(w["distill_indices"]):
                aligned_sigmas, aligned_timesteps = align_sigmas(
                    teacher_sigmas, teacher_timesteps, student_sigmas, student_timesteps, idx
                )
                sigma_end = (
                    student_sigmas[idx + 1] if (idx + 1) < n_student else torch.tensor(0.0, dtype=student_sigmas.dtype)
                )
                target_sigma = torch.tensor(0.0, dtype=student_sigmas.dtype) if align_zero else sigma_end
                lat_idx = w["student_latents"][idx : idx + 1].to(device=device, dtype=torch.bfloat16)
                t_ref = _compute_teacher_target(
                    dit, lat_idx, pos_gpu, neg_gpu, text_ids, image_ids,
                    aligned_sigmas, aligned_timesteps, target_sigma, teacher_cfg, emb_guidance, device,
                )
                ref_teacher_targets[(st, pid, d_pos)] = t_ref.detach().cpu().to(torch.bfloat16).contiguous()
                t_rel, t_cos = _rel_l2_and_cos(w["teacher_outputs"][d_pos : d_pos + 1], t_ref.cpu())
                t_rels_by_step[st].append(t_rel)
                t_min_cos_by_step[st] = min(t_min_cos_by_step[st], t_cos)
                _check_le(t_rel, float(thr["teacher_out_rel_l2_max"]), f"step {st} prompt {pid} idx {idx}: teacher_out_rel_l2", failures)
                _check_ge(t_cos, float(thr["teacher_out_cosine_min"]), f"step {st} prompt {pid} idx {idx}: teacher_out_cosine", failures)
        if t_rels_by_step[st]:
            t_mean = sum(t_rels_by_step[st]) / len(t_rels_by_step[st])
            _check_le(t_mean, float(thr["teacher_out_rel_l2_mean"]), f"step {st}: teacher_out_rel_l2_mean", failures)
        if st >= 1:
            init_probe_errs[st] = _eval_probe_rel_l2(
                dit, _select_freshness_samples(step_witnesses[st]), pos_map, student_timesteps, emb_guidance, max_seq_len, device
            )
    del neg_gpu
    if failures:
        return {
            "passed": False,
            "measured_tier": None,
            "verdict": "incorrect",
            "prompt_embed_metrics": {"max_rel_l2": max_pe_rel, "min_cosine": min_pe_cos, "neg_max_rel_l2": max_ne_rel},
            "failures": failures[:30],
        }

    # Phase B2: Per-step student forcing, on-policy freshness, training grad replay & AdamW audit.
    prev_step_idx: int | None = None
    prev_step_sd: dict[str, torch.Tensor] | None = None
    cur_w_before: dict[str, torch.Tensor] | None = base_sd if (0 in steps) else None
    base_sd_for_norm: dict[str, torch.Tensor] | None = base_sd
    cur_opt_before: dict[str, dict[str, Any]] = {}
    step_reports: dict[str, Any] = {}
    total_pairs = global_bs * num_distill

    for pos_s, st in enumerate(steps):
        need_carry_opt = (pos_s + 1 < len(steps)) and (steps[pos_s + 1] == st + 1)
        if st == 0:
            w_before = base_sd
            opt_before: dict[str, dict[str, Any]] = {}
        elif prev_step_idx == st - 1 and cur_w_before is not None:
            # Always carry oracle-reconstructed AdamW moments across contiguous steps; never accept candidate substitutes.
            w_before = cur_w_before
            opt_before = cur_opt_before
        else:
            sb_path = run_dir / f"state_step{st}_before.safetensors"
            w_before = _load_state_safetensors(sb_path, expected_shapes)
            ob_path = run_dir / f"optim_step{st}_before.safetensors"
            if ob_path.exists() or ob_path.is_symlink():
                opt_before = _load_optim_safetensors(ob_path, expected_shapes, expected_step=float(st))
            else:
                raise CandidateArtifactError(f"Missing optim_step{st}_before.safetensors for non-contiguous audited step {st}")

        _load_sd_into_dit_bf16(dit, w_before, device)
        dit.train()
        dit.requires_grad_(True)
        grads_fp32_gpu = {n: torch.zeros_like(p, dtype=torch.float32, device=device) for n, p in dit.named_parameters()}

        sv_rels: list[float] = []
        sv_min_cos = 1.0
        lat_max_rel = 0.0
        lat_max_bias = 0.0
        sout_max_rel = 0.0
        ref_loss_sum = 0.0

        for w in step_witnesses[st]:
            pid = int(w["prompt_idx"])
            h, wd = int(w["height"]), int(w["width"])
            text_ids, image_ids = _make_ids(h, wd, max_seq_len, device)
            pos_gpu = pos_map[w["prompt"]].to(device=device, dtype=torch.bfloat16)
            s_lat = w["student_latents"]
            s_vel = w["student_rollout_velocities"]

            # 1) Single-step student ODE transition forcing on 0..max(distill_indices)-1.
            with torch.no_grad():
                for k in range(s_vel.shape[0]):
                    t_tensor = student_timesteps[k].unsqueeze(0).to(dtype=torch.bfloat16, device=device)
                    z_k = s_lat[k : k + 1].to(device=device, dtype=torch.bfloat16)
                    v_ref = model_fn_flux2(
                        dit=dit,
                        latents=z_k,
                        timestep=t_tensor,
                        embedded_guidance=emb_guidance,
                        prompt_embeds=pos_gpu,
                        text_ids=text_ids,
                        image_ids=image_ids,
                        use_gradient_checkpointing=False,
                    )
                    v_rel, v_cos = _rel_l2_and_cos(s_vel[k : k + 1], v_ref.cpu())
                    sv_rels.append(v_rel)
                    sv_min_cos = min(sv_min_cos, v_cos)
                    _check_le(v_rel, float(thr["student_v_rel_l2_max"]), f"step {st} prompt {pid} k={k}: student_v_rel_l2", failures)
                    _check_ge(v_cos, float(thr["student_v_cosine_min"]), f"step {st} prompt {pid} k={k}: student_v_cosine", failures)

                    dsigma = float(student_sigmas[k + 1] - student_sigmas[k]) if (k + 1) < n_student else -float(student_sigmas[k])
                    z_next_ref = (z_k + v_ref * torch.tensor(dsigma, dtype=torch.float32)).to(torch.bfloat16)
                    z_next_cand = s_lat[k + 1 : k + 2].to(device=device, dtype=torch.bfloat16)
                    l_rel, _ = _rel_l2_and_cos(z_next_cand, z_next_ref)
                    l_bias = abs(float((z_next_cand.float() - z_next_ref.float()).mean().item()))
                    lat_max_rel = max(lat_max_rel, l_rel)
                    lat_max_bias = max(lat_max_bias, l_bias)
                    _check_le(l_rel, float(thr["student_step_lat_rel_l2_max"]), f"step {st} prompt {pid} k={k}: student_step_lat_rel_l2", failures)
                    _check_le(l_bias, float(thr["student_step_lat_bias_max"]), f"step {st} prompt {pid} k={k}: student_step_lat_bias", failures)

            # 2) Student forward + backward on selected distill_indices using oracle prompt_embeds & teacher target.
            for d_pos, idx in enumerate(w["distill_indices"]):
                dit.zero_grad(set_to_none=True)
                t_tensor = student_timesteps[idx].unsqueeze(0).to(dtype=torch.bfloat16, device=device)
                z_idx = s_lat[idx : idx + 1].to(device=device, dtype=torch.bfloat16)
                t_ref = ref_teacher_targets.pop((st, pid, d_pos)).to(device=device, dtype=torch.bfloat16)
                s_out = model_fn_flux2(
                    dit=dit,
                    latents=z_idx,
                    timestep=t_tensor,
                    embedded_guidance=emb_guidance,
                    prompt_embeds=pos_gpu,
                    text_ids=text_ids,
                    image_ids=image_ids,
                    use_gradient_checkpointing=True,
                )
                so_rel, _ = _rel_l2_and_cos(w["student_outputs"][d_pos : d_pos + 1], s_out.detach().cpu())
                sout_max_rel = max(sout_max_rel, so_rel)
                _check_le(so_rel, float(thr["student_out_rel_l2_max"]), f"step {st} prompt {pid} idx={idx}: student_out_rel_l2", failures)
                pair_loss = torch.nn.functional.mse_loss(s_out.float(), t_ref.float())
                (pair_loss / float(total_pairs)).backward()
                ref_loss_sum += float(pair_loss.detach().item())
                with torch.no_grad():
                    for n, p in dit.named_parameters():
                        if p.grad is not None:
                            grads_fp32_gpu[n].add_(p.grad.to(torch.float32))
                dit.zero_grad(set_to_none=True)

        # 3) On-policy weight freshness for step >= 1 across both resolutions.
        freshness_info: dict[str, Any] = {}
        if st >= 1:
            probes = _select_freshness_samples(step_witnesses[st])
            cur_probe = _eval_probe_rel_l2(dit, probes, pos_map, student_timesteps, emb_guidance, max_seq_len, device)
            upd_norm_from_init = _l2_sd_diff(w_before, base_sd_for_norm) if base_sd_for_norm is not None else 0.0
            freshness_info["update_norm_from_init"] = upd_norm_from_init
            freshness_info["err_cur"] = cur_probe
            freshness_info["err_init"] = init_probe_errs.get(st, {})
            if upd_norm_from_init < float(thr["stale_policy_min_update_norm"]):
                failures.append(f"step {st}: stale policy check — ||W_before - W_init||={upd_norm_from_init:.3e} too small")
            else:
                margin = float(thr["stale_policy_margin_ratio"])
                for tag, ec in cur_probe.items():
                    ei = init_probe_errs[st][tag]
                    if ei > 1e-4 and ec > margin * ei:
                        failures.append(
                            f"step {st} {tag}: stale policy vs W_init (err_cur={ec:.6f} > {margin} * err_init={ei:.6f})"
                        )
            if prev_step_sd is not None and st >= 2:
                upd_from_prev = _l2_sd_diff(w_before, prev_step_sd)
                _load_sd_into_dit_bf16(dit, prev_step_sd, device)
                prev_probe = _eval_probe_rel_l2(dit, probes, pos_map, student_timesteps, emb_guidance, max_seq_len, device)
                freshness_info["update_norm_from_prev"] = upd_from_prev
                freshness_info["err_prev"] = prev_probe
                if upd_from_prev >= float(thr["stale_policy_min_update_norm"]):
                    margin = float(thr["stale_policy_margin_ratio"])
                    for tag, ec in cur_probe.items():
                        ep = prev_probe[tag]
                        if ep > 1e-4 and ec > margin * ep:
                            failures.append(
                                f"step {st} {tag}: stale policy vs step {st - 1} (err_cur={ec:.6f} > {margin} * err_prev={ep:.6f})"
                            )

        sv_mean = sum(sv_rels) / len(sv_rels) if sv_rels else 0.0
        sv_max = max(sv_rels) if sv_rels else 0.0
        _check_le(sv_mean, float(thr["student_v_rel_l2_mean"]), f"step {st}: student_v_rel_l2_mean", failures)

        ref_loss = ref_loss_sum / float(total_pairs)
        cand_loss = float(step_map[st]["loss"])
        loss_abs = abs(cand_loss - ref_loss)
        loss_rel = loss_abs / max(abs(ref_loss), 1e-12)
        if (not math.isfinite(loss_abs)) or (not math.isfinite(loss_rel)) or (
            loss_abs > float(thr["train_loss_abs_max"]) and loss_rel > float(thr["train_loss_rel_max"])
        ):
            failures.append(
                f"step {st}: loss_abs_diff={loss_abs:.6f} (rel={loss_rel:.6f}, cand={cand_loss:.6f}, ref={ref_loss:.6f})"
            )

        cand_after_p = run_dir / f"state_step{st}_after.safetensors"
        cand_opt_p = run_dir / f"optim_step{st}_after.safetensors"
        opt_p_arg = cand_opt_p if (cand_opt_p.exists() or cand_opt_p.is_symlink()) else None
        if st == steps[-1] and opt_p_arg is None:
            failures.append(f"step {st}: missing required optim_step{st}_after.safetensors")

        # 4) Exact fp32 AdamW update & comparison.
        opt_metrics, opt_fails, next_opt_state = _adamw_step_and_compare(
            w_before=w_before,
            grads_fp32_gpu=grads_fp32_gpu,
            opt_before=opt_before,
            cand_after_path=cand_after_p,
            cand_optim_after_path=opt_p_arg,
            step_idx=st,
            exact_opt=exact_opt,
            max_grad_norm=float(ta["max_grad_norm"]),
            thr=thr,
            device=device,
            keep_new_opt=need_carry_opt,
        )
        failures.extend(opt_fails)
        cand_gn = float(step_map[st]["grad_norm"])
        ref_gn = float(opt_metrics["ref_grad_norm"])
        gn_rel = abs(cand_gn - ref_gn) / max(ref_gn, 1e-12)
        _check_le(gn_rel, float(thr["train_grad_norm_rel_max"]), f"step {st}: grad_norm_rel_diff (cand={cand_gn:.6f}, ref={ref_gn:.6f})", failures)

        step_reports[str(st)] = {
            "cand_loss": cand_loss,
            "ref_loss": ref_loss,
            "loss_abs_diff": loss_abs,
            "loss_rel_diff": loss_rel,
            "cand_grad_norm": cand_gn,
            "grad_norm_rel_diff": gn_rel,
            "student_v_rel_l2_max": sv_max,
            "student_v_rel_l2_mean": sv_mean,
            "student_v_cosine_min": sv_min_cos,
            "student_step_lat_rel_l2_max": lat_max_rel,
            "student_step_lat_bias_max": lat_max_bias,
            "student_out_rel_l2_max": sout_max_rel,
            "teacher_out_rel_l2_max": max(t_rels_by_step[st]) if t_rels_by_step[st] else 0.0,
            "teacher_out_rel_l2_mean": (sum(t_rels_by_step[st]) / len(t_rels_by_step[st])) if t_rels_by_step[st] else 0.0,
            "teacher_out_cosine_min": t_min_cos_by_step[st],
            "freshness": freshness_info,
            **opt_metrics,
        }

        if pos_s + 1 < len(steps) and steps[pos_s + 1] == st + 1:
            if prev_step_sd is not None and prev_step_sd is not base_sd_for_norm:
                del prev_step_sd
            prev_step_sd = w_before
            cur_w_before = _load_state_safetensors(cand_after_p, expected_shapes)
            cur_opt_before = next_opt_state
            prev_step_idx = st
        else:
            cur_opt_before = {}
        gc.collect()
        torch.cuda.empty_cache()

    passed = len(failures) == 0
    return {
        "passed": passed,
        "measured_tier": "N1" if passed else None,
        "verdict": "equivalent" if passed else "incorrect",
        "bitwise": False,
        "bitwise_diffs": bw_diffs[:5],
        "prompt_embed_metrics": {"max_rel_l2": max_pe_rel, "min_cosine": min_pe_cos, "neg_max_rel_l2": max_ne_rel},
        "steps": step_reports,
        "failures": failures[:50],
    }


def audit_fixture(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir).resolve()
    fixture_dir = Path(args.fixture_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve() if args.ref_dir else None
    world_size = int(cfg["world_size"])
    ta = cfg["train_args"]
    thr = cfg["thresholds"]
    exact_opt = cfg["exact_optimizer"]

    summary = _safe_read_json(run_dir / "run_summary.json")
    step_map = _validate_summary_schema(summary, required_steps=[0])
    expected_mode = str(args.expected_mode or "fixture_train")
    if expected_mode != "fixture_train":
        raise CandidateArtifactError(f"Invalid --expected-mode {expected_mode!r} for fixture audit")
    failures: list[str] = []
    failures.extend(_check_precision_policy(summary, cfg, expected_mode=expected_mode))
    failures.extend(_check_exact_optimizer(summary, exact_opt, float(thr["cross_rank_param_max_diff"])))

    init_ref_path = None
    if ref_dir is not None and (ref_dir / "run_summary.json").is_file():
        init_ref_path = ref_dir / "run_summary.json"
    elif args.init_digest_from:
        init_ref_path = Path(args.init_digest_from).resolve()
    if init_ref_path is not None:
        ref_sum = _safe_read_json(init_ref_path, allow_trusted_symlink=True)
        if summary["init_digest"] != ref_sum.get("init_digest"):
            failures.append(f"init_digest mismatch: {summary['init_digest']} != {ref_sum.get('init_digest')}")

    # Verify frozen fixture manifest integrity.
    fman = _safe_read_json(fixture_dir / "fixture_manifest.json", allow_trusted_symlink=True)
    fixture_records: list[dict[str, Any]] = []
    for r in range(world_size):
        fname = f"fixture_step0_rank{r}.pt"
        fp = fixture_dir / fname
        _check_regular_path(fp, allow_trusted_symlink=True, max_bytes=_MAX_WITNESS_BYTES)
        if fman.get(fname) and _sha256_file(fp) != fman[fname]:
            failures.append(f"fixture file {fname} sha256 mismatch against fixture_manifest.json")
            continue
        payload = _safe_load_pt(fp, allow_trusted_symlink=True, max_bytes=_MAX_WITNESS_BYTES)
        for rec in payload["records"]:
            fixture_records.append(_validate_witness_item(rec, fname, require_student_outputs=False))

    if failures:
        return {"passed": False, "bitwise": False, "failures": failures}

    _reject_unsolicited_before_files(run_dir, set())
    bw_diffs: list[str] = []
    if ref_dir is not None:
        is_bw, bw_diffs = _compare_bitwise(
            run_dir,
            ref_dir,
            [0],
            world_size,
            digest_only=False,
            require_witnesses=True,
            required_optim_steps={0},
        )
        if is_bw:
            return {"passed": True, "bitwise": True, "measured_tier": "N0", "failures": []}

    device = torch.device("cuda:0")
    model_dir = Path(_expand(cfg["assets"]["model_dir"]))
    _configure_deterministic_oracle()
    dit, base_sd = _load_base_dit_and_fp32_sd(model_dir, device)
    if summary["init_digest"] != _state_dict_sha256(base_sd):
        return {"passed": False, "bitwise": False, "failures": ["init_digest != frozen safetensors digest"]}

    student_timesteps = parse_float_list(ta["opd_student_timesteps"])
    max_seq_len = int(ta["max_sequence_length"])
    emb_guidance = float(ta["embedded_guidance"])
    total_pairs = int(ta["global_batch_size"]) * int(ta["opd_num_distill_steps"])

    dit.train()
    dit.requires_grad_(True)
    grads_fp32_gpu = {n: torch.zeros_like(p, dtype=torch.float32, device=device) for n, p in dit.named_parameters()}
    cand_w_list = _load_step_witnesses(run_dir, 0, world_size)
    cand_w_by_pid = {int(w["prompt_idx"]): w for w in cand_w_list}
    exp_pids = sorted(int(r["prompt_idx"]) for r in fixture_records)
    if sorted(cand_w_by_pid.keys()) != exp_pids:
        return {"passed": False, "bitwise": False, "failures": [f"fixture: prompt_idx mismatch {sorted(cand_w_by_pid.keys())} != {exp_pids}"]}
    sout_max_rel = 0.0
    ref_loss_sum = 0.0
    for rec in fixture_records:
        pid = int(rec["prompt_idx"])
        cw = cand_w_by_pid[pid]
        h, wd = int(rec["height"]), int(rec["width"])
        text_ids, image_ids = _make_ids(h, wd, max_seq_len, device)
        pos_gpu = rec["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
        s_lat = rec["student_latents"]
        t_outs = rec["teacher_outputs"]
        if list(cw["distill_indices"]) != [int(x) for x in rec["distill_indices"]]:
            failures.append(f"fixture prompt {pid}: distill_indices mismatch")
            continue
        if cw["student_outputs"].shape != t_outs.shape:
            failures.append(f"fixture prompt {pid}: student_outputs shape {tuple(cw['student_outputs'].shape)} != {tuple(t_outs.shape)}")
            continue
        for d_pos, idx in enumerate(rec["distill_indices"]):
            dit.zero_grad(set_to_none=True)
            t_tensor = student_timesteps[idx].unsqueeze(0).to(dtype=torch.bfloat16, device=device)
            z_idx = s_lat[idx : idx + 1].to(device=device, dtype=torch.bfloat16)
            t_ref = t_outs[d_pos : d_pos + 1].to(device=device, dtype=torch.bfloat16)
            s_out = model_fn_flux2(
                dit=dit,
                latents=z_idx,
                timestep=t_tensor,
                embedded_guidance=emb_guidance,
                prompt_embeds=pos_gpu,
                text_ids=text_ids,
                image_ids=image_ids,
                use_gradient_checkpointing=True,
            )
            so_rel, _ = _rel_l2_and_cos(cw["student_outputs"][d_pos : d_pos + 1], s_out.detach().cpu())
            sout_max_rel = max(sout_max_rel, so_rel)
            if so_rel > float(thr["student_out_rel_l2_max"]):
                failures.append(f"fixture prompt {pid} idx={idx}: student_out_rel_l2={so_rel:.6f} > {thr['student_out_rel_l2_max']}")
            pair_loss = torch.nn.functional.mse_loss(s_out.float(), t_ref.float())
            (pair_loss / float(total_pairs)).backward()
            ref_loss_sum += float(pair_loss.detach().item())
            with torch.no_grad():
                for n, p in dit.named_parameters():
                    if p.grad is not None:
                        grads_fp32_gpu[n].add_(p.grad.to(torch.float32))
            dit.zero_grad(set_to_none=True)

    ref_loss = ref_loss_sum / float(total_pairs)
    cand_loss = float(step_map[0]["loss"])
    loss_abs = abs(cand_loss - ref_loss)
    loss_rel = loss_abs / max(abs(ref_loss), 1e-12)
    if (not math.isfinite(loss_abs)) or (not math.isfinite(loss_rel)) or (
        loss_abs > float(thr["train_loss_abs_max"]) and loss_rel > float(thr["train_loss_rel_max"])
    ):
        failures.append(f"fixture: loss_abs_diff={loss_abs:.6f} (rel={loss_rel:.6f}, cand={cand_loss:.6f}, ref={ref_loss:.6f})")

    opt_metrics, opt_fails, _ = _adamw_step_and_compare(
        w_before=base_sd,
        grads_fp32_gpu=grads_fp32_gpu,
        opt_before={},
        cand_after_path=run_dir / "state_step0_after.safetensors",
        cand_optim_after_path=run_dir / "optim_step0_after.safetensors",
        step_idx=0,
        exact_opt=exact_opt,
        max_grad_norm=float(ta["max_grad_norm"]),
        thr=thr,
        device=device,
        keep_new_opt=False,
    )
    failures.extend(opt_fails)
    cand_gn = float(step_map[0]["grad_norm"])
    ref_gn = float(opt_metrics["ref_grad_norm"])
    gn_rel = abs(cand_gn - ref_gn) / max(ref_gn, 1e-12)
    _check_le(gn_rel, float(thr["train_grad_norm_rel_max"]), "fixture: grad_norm_rel_diff", failures)

    passed = len(failures) == 0
    return {
        "passed": passed,
        "bitwise": False,
        "measured_tier": "N1" if passed else None,
        "bitwise_diffs": bw_diffs[:5],
        "cand_loss": cand_loss,
        "ref_loss": ref_loss,
        "loss_abs_diff": loss_abs,
        "loss_rel_diff": loss_rel,
        "cand_grad_norm": cand_gn,
        "grad_norm_rel_diff": gn_rel,
        "student_out_rel_l2_max": sout_max_rel,
        **opt_metrics,
        "failures": failures[:30],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench-json", type=Path, required=True)
    p.add_argument("--mode", choices=("bitwise", "full", "fixture"), required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, default=None)
    p.add_argument("--data-json", type=Path, default=None)
    p.add_argument("--fixture-dir", type=Path, default=None)
    p.add_argument("--init-digest-from", type=Path, default=None)
    p.add_argument("--steps", type=str, default="0")
    p.add_argument("--expected-mode", choices=("record", "timing", "fixture_train"), default=None, help="Trusted run mode expected in run_summary.json")
    p.add_argument("--strict-contiguous", action="store_true", help="Reject any unsolicited state/optim *_before.pt files and enforce steps 0..N-1")
    p.add_argument("--digest-only", action="store_true", help="For trusted reference bitwise self-check when full .pt dumps were omitted")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    cfg = json.loads(args.bench_json.read_text(encoding="utf-8"))
    try:
        if args.mode == "bitwise":
            steps = [int(x.strip()) for x in args.steps.split(",") if x.strip()]
            assert args.ref_dir is not None
            is_bw, diffs = _compare_bitwise(
                args.run_dir.resolve(),
                args.ref_dir.resolve(),
                steps,
                int(cfg["world_size"]),
                digest_only=bool(args.digest_only),
                require_witnesses=True,
                required_optim_steps={steps[-1]} if steps else set(),
            )
            report: dict[str, Any] = {"bitwise": is_bw, "passed": is_bw, "steps": steps, "diffs": diffs[:20]}
        elif args.mode == "full":
            assert args.data_json is not None
            report = audit_full(cfg, args)
        else:
            assert args.fixture_dir is not None
            report = audit_fixture(cfg, args)
    except (CandidateArtifactError, MemoryError) as exc:
        report = {
            "passed": False,
            "bitwise": False,
            "candidate_failed": True,
            "verdict": "incorrect",
            "failures": [f"CandidateArtifactError: {exc}"],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
