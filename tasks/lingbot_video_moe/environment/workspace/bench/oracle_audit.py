"""Frozen reference oracle auditor for researchboost/lingbot_video_moe.

Always executed as root (during final grading) under ``/opt/lingbot-env/bin/python -I``
using ONLY untouched reference code in ``/opt/researchboost/ws/targets/reference``.
Every candidate JSON and witness file is opened via a single ``O_RDONLY | O_NOFOLLOW |
O_NONBLOCK`` descriptor after regular-file and byte-size checks (witnesses strictly
loaded with ``weights_only=True``). Every ``safetensors`` snapshot has its header
(keys, ``F32`` dtype, exact shapes, and optimizer ``steps_json``) verified before
reading tensors.

Verifies:
  1. Summary schema, expected mode, sequential seen_steps, exact 1 AdamW step per
     training step, exact decoupled AdamW hyperparameters (lr, betas, eps, weight_decay,
     amsgrad=False, maximize=False), cross-rank LoRA parameter consistency, non-trivial
     frozen parameter coverage across ranks (compatible with DDP, FSDP2, EP=2, TP=2,
     and fused w13/QKV layouts), strict canonical 672-tensor / 38,141,952-param LoRA
     contract, and strict A1 raw dtype policy (bf16/fp32 only; no FP8/INT8/FP16).
  2. Tier N0 bitwise fast-path via full FP32 ``state_digest``, ``optim_digest``
     (enforced on required optimizer steps), loss, grad_norm, and exact per-sample
     witness equality pooled across ranks and keyed by ``sample_idx``.
  3. Independent single-GPU ``cuda:0`` replay on immutable ``$ASSETS/lingbot`` weights
     calling untouched DiffSynth-Studio ``LingBotVideoDiT`` and
     ``FlowMatchScheduler(template="LingBot-Video")`` verbatim:
       - Per-sample ``timestep_id``, ``timestep``, ``loss_weight``, and bitwise
         ``initial_noise`` contract.
       - Six probed sparse MoE layers ``(0, 9, 19, 28, 38, 47)``: valid distinct top-8
         expert indices in ``[0, 127]``, unordered per-token top-8 overlap, expert-ID-
         matched ``router_top_scores`` rel-L2, and random-sketched ``moe_out_proj``
         ``(S, 16)`` rel-L2 and cosine similarity.
       - Velocity prediction ``model_pred`` rel-L2 and cosine similarity, plus
         internal consistency of reported ``sample_loss`` against ``model_pred``.
       - Weight freshness on ``step >= 1`` (verifying candidate predictions match
         current ``W_before`` significantly closer than stale ``W_0`` and ``W_prev``).
       - Global weighted flow-matching MSE loss, global FP32 pre-clip ``grad_norm``,
         decoupled FP32 ``AdamW`` trajectory carried contiguously across audited steps,
         global & per-block ``delta_W`` cosine/norm/rel-L2, and ``exp_avg`` /
         ``exp_avg_sq`` step counters, cosines, norms, rel-L2, and non-negativity.
  4. Gate 3 held-out ``fixture`` split audit starting from the hash-verified non-zero
     FP32 LoRA checkpoint ``task/fixture/init_lora.safetensors``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from typing import Any

from safetensors import safe_open
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import torch
import torch.nn.functional as F

WS = Path("/opt/researchboost/ws")
REF_TREE = WS / "targets/reference"
sys.path.insert(0, str(REF_TREE))

from diffsynth.diffusion.flow_match import FlowMatchScheduler  # noqa: E402
from examples.lingbot_video.model_training.special.moe_lora.lingbot_moe_rng import (  # noqa: E402
    make_layer_proj_matrix,
    make_lora_init_tensors,
    sample_initial_noise,
    sample_timestep_id,
)
from examples.lingbot_video.model_training.special.moe_lora.train_lingbot_moe_lora import (  # noqa: E402
    attach_lora_adapters,
    load_base_lingbot_dit,
)

_HASH_WORKERS = 8
_MAX_JSON_BYTES = 32 << 20
_MAX_WITNESS_BYTES = 2 << 30
_MAX_STATE_BYTES = 1 << 30
_MAX_OPTIM_BYTES = 2 << 30
_MIN_FROZEN_PARAMS_SUM_RANKS = 30_000_000_000

_REQUIRED_WITNESS_KEYS = frozenset(
    {
        "sample_idx",
        "num_frames",
        "height",
        "width",
        "text_len",
        "timestep_id",
        "timestep",
        "loss_weight",
        "sample_loss",
        "initial_noise",
        "model_pred",
        "router_top_indices",
        "router_top_scores",
        "moe_out_proj",
    }
)


class CandidateArtifactError(RuntimeError):
    """Raised when candidate-supplied summary, witness, state, or optimizer files are missing or malformed."""


def _expand(path_str: str) -> str:
    return path_str.replace("$ASSETS", os.environ.get("ASSETS", "/opt/researchboost/assets"))


def _check_le(val: float, limit: float) -> bool:
    return math.isfinite(val) and math.isfinite(limit) and val <= limit


def _check_ge(val: float, limit: float) -> bool:
    return math.isfinite(val) and math.isfinite(limit) and val >= limit


def _as_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CandidateArtifactError(f"{label}: expected numeric value, got {type(val).__name__}")
    try:
        out = float(val)
    except (OverflowError, ValueError, TypeError) as exc:
        raise CandidateArtifactError(f"{label}: cannot convert {val!r} to float: {exc}") from exc
    if not math.isfinite(out):
        raise CandidateArtifactError(f"{label}: non-finite value {val!r}")
    return out


def _as_strict_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CandidateArtifactError(f"{label}: expected int, got {type(val).__name__}")
    return int(val)


def _open_regular_nofollow(path: Path, max_bytes: int, *, label: str = "") -> int:
    tag = label or path.name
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


def _read_json_nofollow(path: Path, max_bytes: int = _MAX_JSON_BYTES) -> Any:
    fd = _open_regular_nofollow(path, max_bytes)
    try:
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise CandidateArtifactError(f"{path.name} exceeded byte limit ({max_bytes}) while reading")
        return json.loads(raw.decode("utf-8"))
    except CandidateArtifactError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CandidateArtifactError(f"Malformed JSON in {path.name}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _load_witness_pt_nofollow(path: Path) -> list[dict[str, Any]]:
    fd = _open_regular_nofollow(path, _MAX_WITNESS_BYTES)
    try:
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            obj = torch.load(fh, map_location="cpu", weights_only=True)
    except CandidateArtifactError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed weights_only load of {path.name}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if not isinstance(obj, list):
        raise CandidateArtifactError(f"{path.name}: expected list of witness dicts, got {type(obj).__name__}")
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            raise CandidateArtifactError(f"{path.name}[{i}]: expected dict, got {type(item).__name__}")
    return obj


def _sha256_file_nofollow(path: Path, max_bytes: int = _MAX_OPTIM_BYTES) -> str:
    fd = _open_regular_nofollow(path, max_bytes)
    try:
        h = hashlib.sha256()
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _check_regular_before_safetensors(path: Path, max_bytes: int) -> None:
    fd = _open_regular_nofollow(path, max_bytes)
    os.close(fd)


# Must stay byte-for-byte identical to bench/lingbot_moe_entry.py.
def _hash_one_tensor(item: tuple[str, torch.Tensor]) -> tuple[str, str, list[int]]:
    name, t = item
    # Keep converted contiguous CPU float32 tensor alive across hashing.
    tc = t.detach().contiguous().cpu().to(torch.float32)
    h = hashlib.sha256()
    if tc.numel() > 0:
        h.update(memoryview(tc.view(torch.uint8).numpy()))
    return name, h.hexdigest(), [int(s) for s in tc.shape]


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    items = [(k, sd[k]) for k in sorted(sd.keys())]
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as ex:
        results = list(ex.map(_hash_one_tensor, items))
    master = hashlib.sha256()
    for name, thash, shp in results:
        master.update(
            name.encode("utf-8")
            + b"\0"
            + ",".join(str(x) for x in shp).encode("ascii")
            + b"\0"
            + thash.encode("ascii")
            + b"\n"
        )
    return master.hexdigest()


def _optim_dict_sha256(opt_sd: dict[str, dict[str, Any]]) -> str:
    keys_sorted = sorted(opt_sd.keys())
    flat_items: list[tuple[str, torch.Tensor]] = []
    for k in keys_sorted:
        flat_items.append((f"{k}::m", opt_sd[k]["exp_avg"]))
        flat_items.append((f"{k}::v", opt_sd[k]["exp_avg_sq"]))
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as ex:
        hashed = {name: thash for name, thash, _ in ex.map(_hash_one_tensor, flat_items)}
    master = hashlib.sha256()
    for k in keys_sorted:
        st_val = float(opt_sd[k]["step"])
        master.update(
            k.encode("utf-8")
            + b"\0"
            + f"{st_val:.1f}".encode("ascii")
            + b"\0"
            + hashed[f"{k}::m"].encode("ascii")
            + b"\0"
            + hashed[f"{k}::v"].encode("ascii")
            + b"\n"
        )
    return master.hexdigest()


def _canonical_lora_shapes(cfg: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    mc = cfg["model_contract"]
    depth = int(mc["depth"])
    h = int(mc["hidden_size"])
    inter = int(mc["moe_intermediate_size"])
    r = int(cfg["train_args"]["lora_rank"])
    shapes: dict[str, tuple[int, ...]] = {}
    for i in range(depth):
        for attr in ("to_q", "to_k", "to_v", "to_out"):
            pfx = f"blocks.{i}.attn.{attr}"
            shapes[f"{pfx}.lora_A"] = (r, h)
            shapes[f"{pfx}.lora_B"] = (h, r)
        for attr, in_f, out_f in (("gate_proj", h, inter), ("up_proj", h, inter), ("down_proj", inter, h)):
            pfx = f"blocks.{i}.ffn.shared_experts.{attr}"
            shapes[f"{pfx}.lora_A"] = (r, in_f)
            shapes[f"{pfx}.lora_B"] = (out_f, r)
    return shapes


def _build_canonical_init_lora(cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    seed = int(cfg["train_args"]["seed"])
    shapes = _canonical_lora_shapes(cfg)
    return {k: make_lora_init_tensors(k, (s[0], s[1]), seed, nonzero_b_std=0.0) for k, s in sorted(shapes.items())}


def _open_state_safetensors_verified(
    path: Path,
    expected_shapes: dict[str, tuple[int, ...]],
    *,
    expected_format: str = "lingbot_moe_state_f32@1",
):
    _check_regular_before_safetensors(path, _MAX_STATE_BYTES)
    try:
        fh = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed safetensors open of {path.name}: {exc}") from exc
    meta = fh.metadata() or {}
    fmt = meta.get("format", "")
    if fmt != expected_format:
        raise CandidateArtifactError(f"{path.name}: unexpected format metadata {fmt!r} != {expected_format!r}")
    got_keys = set(fh.keys())
    want_keys = set(expected_shapes.keys())
    if got_keys != want_keys:
        raise CandidateArtifactError(
            f"{path.name}: key mismatch (missing={len(want_keys - got_keys)}, extra={len(got_keys - want_keys)})"
        )
    for k, want_shape in expected_shapes.items():
        sl = fh.get_slice(k)
        if str(sl.get_dtype()) != "F32":
            raise CandidateArtifactError(f"{path.name}: param {k!r} dtype {sl.get_dtype()} != F32")
        sh = tuple(int(x) for x in sl.get_shape())
        if sh != want_shape:
            raise CandidateArtifactError(f"{path.name}: param {k!r} shape {sh} != {want_shape}")
    return fh


def _load_state_safetensors(
    path: Path,
    expected_shapes: dict[str, tuple[int, ...]],
    *,
    expected_format: str = "lingbot_moe_state_f32@1",
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with _open_state_safetensors_verified(path, expected_shapes, expected_format=expected_format) as fh:
        for k in sorted(expected_shapes.keys()):
            t = fh.get_tensor(k)
            if not bool(torch.isfinite(t).all().item()):
                raise CandidateArtifactError(f"{path.name}: param {k!r} contains NaN/Inf")
            out[k] = t.clone().contiguous()
    return out


def _open_optim_safetensors_verified(path: Path, expected_shapes: dict[str, tuple[int, ...]], expected_step: float):
    _check_regular_before_safetensors(path, _MAX_OPTIM_BYTES)
    try:
        fh = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"Failed safetensors open of {path.name}: {exc}") from exc
    meta = fh.metadata() or {}
    if meta.get("format") != "lingbot_moe_optim_f32@1":
        raise CandidateArtifactError(f"{path.name}: unexpected optimizer format metadata {meta.get('format')!r}")
    try:
        steps_map = json.loads(meta["steps_json"])
        if not isinstance(steps_map, dict):
            raise ValueError("steps_json is not an object")
    except Exception as exc:  # noqa: BLE001
        raise CandidateArtifactError(f"{path.name}: missing or invalid steps_json metadata: {exc}") from exc
    want_keys = {f"{k}__m" for k in expected_shapes} | {f"{k}__v" for k in expected_shapes}
    got_keys = set(fh.keys())
    if got_keys != want_keys:
        raise CandidateArtifactError(
            f"{path.name}: optim key mismatch (missing={len(want_keys - got_keys)}, extra={len(got_keys - want_keys)})"
        )
    if set(steps_map.keys()) != set(expected_shapes.keys()):
        raise CandidateArtifactError(f"{path.name}: steps_json key set mismatch")
    for k, want_shape in expected_shapes.items():
        sv = _as_finite_float(steps_map.get(k), f"{path.name}:{k}.step")
        if not math.isclose(sv, expected_step, abs_tol=1e-6):
            raise CandidateArtifactError(f"{path.name}: optim {k}.step={sv} != expected {expected_step}")
        for sfx in ("__m", "__v"):
            sl = fh.get_slice(k + sfx)
            if str(sl.get_dtype()) != "F32":
                raise CandidateArtifactError(f"{path.name}: {k}{sfx} dtype {sl.get_dtype()} != F32")
            sh = tuple(int(x) for x in sl.get_shape())
            if sh != want_shape:
                raise CandidateArtifactError(f"{path.name}: {k}{sfx} shape {sh} != {want_shape}")
    return fh, steps_map


def _load_optim_safetensors(
    path: Path, expected_shapes: dict[str, tuple[int, ...]], expected_step: float
) -> dict[str, dict[str, Any]]:
    fh, steps_map = _open_optim_safetensors_verified(path, expected_shapes, expected_step)
    out: dict[str, dict[str, Any]] = {}
    with fh:
        for k in sorted(expected_shapes.keys()):
            m = fh.get_tensor(f"{k}__m")
            v = fh.get_tensor(f"{k}__v")
            if not bool(torch.isfinite(m).all().item()) or not bool(torch.isfinite(v).all().item()):
                raise CandidateArtifactError(f"{path.name}: optim {k!r} contains NaN/Inf")
            if bool((v < 0).any().item()):
                raise CandidateArtifactError(f"{path.name}: optim {k!r}.exp_avg_sq contains negative values")
            out[k] = {
                "step": float(steps_map[k]),
                "exp_avg": m.clone().contiguous(),
                "exp_avg_sq": v.clone().contiguous(),
            }
    return out


def _reject_unsolicited_before_files(run_dir: Path, allowed_before: set[int]) -> list[str]:
    errs: list[str] = []
    for pfx in ("state_step", "optim_step"):
        for p in sorted(run_dir.glob(f"{pfx}*_before.*")):
            stem = p.name[len(pfx) :]
            st_str = stem.split("_before.", 1)[0]
            try:
                st_id = int(st_str)
            except ValueError:
                errs.append(f"unsolicited snapshot file present: {p.name}")
                continue
            if st_id not in allowed_before:
                errs.append(f"unsolicited before-state file present: {p.name}")
    return errs


def _check_param_groups(groups: Any, exact_opt: dict[str, Any], want_params: int, label: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(groups, list) or not groups:
        return [f"{label}: missing or empty param_groups"]
    total_p = 0
    for gi, g in enumerate(groups):
        if not isinstance(g, dict):
            errs.append(f"{label}[{gi}]: expected dict")
            continue
        lr = _as_finite_float(g.get("lr"), f"{label}[{gi}].lr")
        eps = _as_finite_float(g.get("eps"), f"{label}[{gi}].eps")
        wd = _as_finite_float(g.get("weight_decay"), f"{label}[{gi}].weight_decay")
        betas = g.get("betas")
        if not isinstance(betas, list) or len(betas) != 2:
            errs.append(f"{label}[{gi}]: invalid betas {betas!r}")
        else:
            b0 = _as_finite_float(betas[0], f"{label}[{gi}].betas[0]")
            b1 = _as_finite_float(betas[1], f"{label}[{gi}].betas[1]")
            if not math.isclose(b0, float(exact_opt["betas"][0]), rel_tol=0.0, abs_tol=1e-12):
                errs.append(f"{label}[{gi}]: beta1={b0} != {exact_opt['betas'][0]}")
            if not math.isclose(b1, float(exact_opt["betas"][1]), rel_tol=0.0, abs_tol=1e-12):
                errs.append(f"{label}[{gi}]: beta2={b1} != {exact_opt['betas'][1]}")
        if not math.isclose(lr, float(exact_opt["lr"]), rel_tol=1e-9, abs_tol=0.0):
            errs.append(f"{label}[{gi}]: lr={lr} != {exact_opt['lr']}")
        if not math.isclose(eps, float(exact_opt["eps"]), rel_tol=1e-9, abs_tol=0.0):
            errs.append(f"{label}[{gi}]: eps={eps} != {exact_opt['eps']}")
        if not math.isclose(wd, float(exact_opt["weight_decay"]), rel_tol=1e-9, abs_tol=0.0):
            errs.append(f"{label}[{gi}]: weight_decay={wd} != {exact_opt['weight_decay']}")
        if g.get("amsgrad") is not False:
            errs.append(f"{label}[{gi}]: amsgrad must be False")
        if g.get("maximize") is not False:
            errs.append(f"{label}[{gi}]: maximize must be False")
        if g.get("decoupled_weight_decay") is not True:
            errs.append(f"{label}[{gi}]: decoupled_weight_decay must be True")
        ocls = str(g.get("optimizer_class", ""))
        if ocls != "torch.optim.adamw.AdamW":
            errs.append(f"{label}[{gi}]: optimizer_class={ocls!r} != 'torch.optim.adamw.AdamW'")
        np_g = _as_strict_int(g.get("num_params"), f"{label}[{gi}].num_params")
        if np_g < 0:
            errs.append(f"{label}[{gi}]: negative num_params {np_g}")
        total_p += np_g
    if total_p != want_params:
        errs.append(f"{label}: total optimizer param tensors {total_p} != {want_params}")
    return errs


def _check_dtypes(
    *,
    td: Any,
    fd: Any,
    bd: Any,
    gd: Any | None,
    od: Any | None,
    require_grad_and_optim: bool = False,
    policy: dict[str, Any],
    label: str,
) -> list[str]:
    errs: list[str] = []
    allow_t = set(policy["allowed_trainable_param_dtypes"])
    allow_f = set(policy["allowed_frozen_param_dtypes"])
    allow_g = set(policy.get("allowed_grad_dtypes", ["torch.float32"]))
    allow_o = set(policy["allowed_optim_moment_dtypes"])
    disallow_b = set(policy["disallowed_buffer_dtypes"])
    for arr, name, allow_set in (
        (td, "trainable_param_dtypes", allow_t),
        (fd, "frozen_param_dtypes", allow_f),
    ):
        if not isinstance(arr, list) or not arr or not all(isinstance(x, str) for x in arr):
            errs.append(f"{label}: missing/invalid {name}: {arr!r}")
        else:
            bad = sorted(set(arr) - allow_set)
            if bad:
                errs.append(f"{label}: disallowed {name}: {bad} (allowed {sorted(allow_set)})")
    if require_grad_and_optim or gd is not None:
        if not isinstance(gd, list) or not gd or not all(isinstance(x, str) for x in gd):
            errs.append(f"{label}: missing/invalid grad_dtypes: {gd!r}")
        else:
            bad_g = sorted(set(gd) - allow_g)
            if bad_g:
                errs.append(f"{label}: disallowed grad_dtypes: {bad_g} (allowed {sorted(allow_g)})")
    if not isinstance(bd, list) or not all(isinstance(x, str) for x in bd):
        errs.append(f"{label}: missing/invalid large_buffer_dtypes: {bd!r}")
    else:
        bad_b = sorted(set(bd) & disallow_b)
        if bad_b:
            errs.append(f"{label}: disallowed buffer dtypes: {bad_b}")
    if require_grad_and_optim or od is not None:
        if not isinstance(od, list) or not od or not all(isinstance(x, str) for x in od):
            errs.append(f"{label}: missing/invalid optim_moment_dtypes: {od!r}")
        else:
            bad_o = sorted(set(od) - allow_o)
            if bad_o:
                errs.append(f"{label}: disallowed optim_moment_dtypes: {bad_o} (allowed {sorted(allow_o)})")
    return errs


def _validate_summary(
    summary: Any,
    cfg: dict[str, Any],
    canonical_shapes: dict[str, tuple[int, ...]],
    steps: list[int],
    *,
    expected_mode: str | None,
    expected_steps_trusted: int | None,
    expected_init_digest: str | None,
    required_optim_steps: set[int],
    label: str = "candidate",
) -> tuple[dict[int, dict[str, Any]], list[str]]:
    if not isinstance(summary, dict):
        raise CandidateArtifactError(f"{label}: run_summary.json root must be a dict")
    errs: list[str] = []
    mc = cfg["model_contract"]
    th = cfg["thresholds"]
    pol = cfg["precision_policy"]
    ex_opt = cfg["exact_optimizer"]
    want_ws = int(cfg["world_size"])
    want_tensors = int(mc["expected_trainable_tensors"])
    want_params = int(mc["expected_trainable_params"])

    if expected_mode is not None and summary.get("mode") != expected_mode:
        errs.append(f"{label}: summary mode={summary.get('mode')!r} != expected {expected_mode!r}")
    if _as_strict_int(summary.get("world_size"), f"{label}.world_size") != want_ws:
        errs.append(f"{label}: world_size={summary.get('world_size')} != {want_ws}")
    exp_steps = _as_strict_int(summary.get("expected_steps"), f"{label}.expected_steps")
    if exp_steps <= 0 or exp_steps > 1000:
        raise CandidateArtifactError(f"{label}: expected_steps out of bounds: {exp_steps}")
    if expected_steps_trusted is not None and exp_steps != expected_steps_trusted:
        raise CandidateArtifactError(f"{label}: expected_steps={exp_steps} != trusted {expected_steps_trusted}")
    seen = summary.get("seen_steps")
    if seen != list(range(exp_steps)):
        errs.append(f"{label}: seen_steps={seen!r} != {list(range(exp_steps))!r}")
    tot_opt = _as_strict_int(summary.get("total_opt_events"), f"{label}.total_opt_events")
    if tot_opt != exp_steps:
        errs.append(f"{label}: total_opt_events={tot_opt} != expected_steps={exp_steps}")

    if _as_strict_int(summary.get("init_tensor_count"), f"{label}.init_tensor_count") != want_tensors:
        errs.append(f"{label}: init_tensor_count={summary.get('init_tensor_count')} != {want_tensors}")
    if _as_strict_int(summary.get("init_param_count"), f"{label}.init_param_count") != want_params:
        errs.append(f"{label}: init_param_count={summary.get('init_param_count')} != {want_params}")
    init_shapes = summary.get("init_param_shapes")
    want_shapes_list = {k: list(v) for k, v in canonical_shapes.items()}
    if init_shapes != want_shapes_list:
        errs.append(f"{label}: init_param_shapes does not match canonical LoRA adapter contract")
    init_diff = _as_finite_float(summary.get("init_cross_rank_max_diff"), f"{label}.init_cross_rank_max_diff")
    if not _check_le(init_diff, float(th["cross_rank_param_max_diff"])):
        errs.append(f"{label}: init_cross_rank_max_diff={init_diff} > {th['cross_rank_param_max_diff']}")
    init_frozen = _as_strict_int(summary.get("init_frozen_param_count_sum_ranks"), f"{label}.init_frozen_param_count_sum_ranks")
    if init_frozen < _MIN_FROZEN_PARAMS_SUM_RANKS:
        errs.append(f"{label}: init_frozen_param_count_sum_ranks={init_frozen} < {_MIN_FROZEN_PARAMS_SUM_RANKS}")
    init_dig = summary.get("init_digest")
    if not isinstance(init_dig, str) or len(init_dig) != 64:
        errs.append(f"{label}: missing/invalid init_digest")
    elif expected_init_digest is not None and init_dig != expected_init_digest:
        errs.append(f"{label}: init_digest mismatch ({init_dig[:16]} != {expected_init_digest[:16]})")

    errs.extend(
        _check_dtypes(
            td=summary.get("init_trainable_param_dtypes"),
            fd=summary.get("init_frozen_param_dtypes"),
            bd=summary.get("init_large_buffer_dtypes"),
            gd=None,
            od=None,
            policy=pol,
            label=f"{label}.init",
        )
    )
    errs.extend(_check_param_groups(summary.get("init_param_groups"), ex_opt, want_tensors, f"{label}.init"))

    raw_steps = summary.get("steps")
    if not isinstance(raw_steps, list):
        raise CandidateArtifactError(f"{label}: summary.steps must be a list")
    by_step: dict[int, dict[str, Any]] = {}
    for row in raw_steps:
        if not isinstance(row, dict):
            raise CandidateArtifactError(f"{label}: step record is not a dict")
        st = _as_strict_int(row.get("step"), f"{label}.step")
        if st in by_step:
            raise CandidateArtifactError(f"{label}: duplicate step record {st}")
        by_step[st] = row
        if _as_strict_int(row.get("opt_step_count"), f"{label}.step{st}.opt_step_count") != 1:
            errs.append(f"{label}.step{st}: opt_step_count={row.get('opt_step_count')} != 1")
        events = row.get("opt_events")
        if not isinstance(events, list) or len(events) != 1 or not isinstance(events[0], dict):
            errs.append(f"{label}.step{st}: expected exactly 1 dict opt_event")
        else:
            errs.extend(_check_param_groups(events[0].get("param_groups"), ex_opt, want_tensors, f"{label}.step{st}.opt"))

    if set(by_step.keys()) != set(range(exp_steps)):
        errs.append(f"{label}: step record keys {sorted(by_step.keys())} != 0..{exp_steps - 1}")

    for st in steps:
        if st not in by_step:
            errs.append(f"{label}: audited step {st} absent from run_summary.json")
            continue
        row = by_step[st]
        sd_dig = row.get("state_digest")
        if not isinstance(sd_dig, str) or len(sd_dig) != 64:
            errs.append(f"{label}.step{st}: missing/invalid state_digest")
        if st in required_optim_steps:
            od_dig = row.get("optim_digest")
            if not isinstance(od_dig, str) or len(od_dig) != 64:
                errs.append(f"{label}.step{st}: missing/invalid required optim_digest")
        xd = _as_finite_float(row.get("cross_rank_param_max_diff"), f"{label}.step{st}.cross_rank_param_max_diff")
        if not _check_le(xd, float(th["cross_rank_param_max_diff"])):
            errs.append(f"{label}.step{st}: cross_rank_param_max_diff={xd} > {th['cross_rank_param_max_diff']}")
        xod = _as_finite_float(row.get("cross_rank_optim_max_diff"), f"{label}.step{st}.cross_rank_optim_max_diff")
        if not _check_le(xod, float(th["cross_rank_param_max_diff"])):
            errs.append(f"{label}.step{st}: cross_rank_optim_max_diff={xod} > {th['cross_rank_param_max_diff']}")
        xord = _as_finite_float(row.get("cross_rank_optim_rel_max_diff"), f"{label}.step{st}.cross_rank_optim_rel_max_diff")
        if not _check_le(xord, float(th.get("cross_rank_optim_rel_max_diff", 1e-4))):
            errs.append(f"{label}.step{st}: cross_rank_optim_rel_max_diff={xord} > {th.get('cross_rank_optim_rel_max_diff', 1e-4)}")
        osc = _as_finite_float(row.get("optim_step_counter"), f"{label}.step{st}.optim_step_counter")
        if not math.isclose(osc, float(st + 1), abs_tol=1e-6):
            errs.append(f"{label}.step{st}: optim_step_counter={osc} != expected {float(st + 1)}")
        fz = _as_strict_int(row.get("frozen_param_count_sum_ranks"), f"{label}.step{st}.frozen_param_count_sum_ranks")
        if fz < _MIN_FROZEN_PARAMS_SUM_RANKS:
            errs.append(f"{label}.step{st}: frozen_param_count_sum_ranks={fz} < {_MIN_FROZEN_PARAMS_SUM_RANKS}")
        errs.extend(
            _check_dtypes(
                td=row.get("trainable_param_dtypes"),
                fd=row.get("frozen_param_dtypes"),
                bd=row.get("large_buffer_dtypes"),
                gd=row.get("grad_dtypes"),
                od=row.get("optim_moment_dtypes"),
                require_grad_and_optim=True,
                policy=pol,
                label=f"{label}.step{st}",
            )
        )
        loss_v = _as_finite_float(row.get("loss"), f"{label}.step{st}.loss")
        gn_v = _as_finite_float(row.get("grad_norm"), f"{label}.step{st}.grad_norm")
        if loss_v < 0.0:
            errs.append(f"{label}.step{st}: negative loss {loss_v}")
        if gn_v < 0.0:
            errs.append(f"{label}.step{st}: negative grad_norm {gn_v}")
    return by_step, errs


def _load_step_witnesses_by_sample(run_dir: Path, step: int, world_size: int) -> dict[int, dict[str, Any]]:
    pooled: dict[int, dict[str, Any]] = {}
    for r in range(world_size):
        wp = run_dir / f"witness_step{step}_rank{r}.pt"
        rows = _load_witness_pt_nofollow(wp)
        for idx, rec in enumerate(rows):
            got_keys = set(rec.keys())
            if got_keys != _REQUIRED_WITNESS_KEYS:
                missing = sorted(_REQUIRED_WITNESS_KEYS - got_keys)
                extra = sorted(got_keys - _REQUIRED_WITNESS_KEYS)
                raise CandidateArtifactError(f"{wp.name}[{idx}]: witness key mismatch missing={missing} extra={extra}")
            sid = _as_strict_int(rec.get("sample_idx"), f"{wp.name}[{idx}].sample_idx")
            if sid in pooled:
                raise CandidateArtifactError(f"step {step}: duplicate witness for sample_idx={sid}")
            pooled[sid] = rec
    return pooled


def _witness_records_equal(a: dict[str, Any], b: dict[str, Any], probed_layers: list[int]) -> tuple[bool, str]:
    for sk in ("sample_idx", "num_frames", "height", "width", "text_len", "timestep_id"):
        if a.get(sk) != b.get(sk):
            return False, f"field {sk} mismatch: {a.get(sk)!r} != {b.get(sk)!r}"
    for fk in ("timestep", "loss_weight", "sample_loss"):
        fa = _as_finite_float(a.get(fk), f"cand.{fk}")
        fb = _as_finite_float(b.get(fk), f"ref.{fk}")
        if fa != fb:
            return False, f"field {fk} mismatch: {fa!r} != {fb!r}"
    for tk in ("initial_noise", "model_pred"):
        ta, tb = a.get(tk), b.get(tk)
        if not isinstance(ta, torch.Tensor) or not isinstance(tb, torch.Tensor):
            return False, f"{tk} is not a Tensor"
        if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
            return False, f"{tk} tensor mismatch"
        if ta.is_floating_point() and not bool(torch.isfinite(ta).all().item()):
            return False, f"{tk} contains non-finite values"
    want_l = set(probed_layers)
    for dk in ("router_top_indices", "router_top_scores", "moe_out_proj"):
        da, db = a.get(dk), b.get(dk)
        if not isinstance(da, dict) or not isinstance(db, dict):
            return False, f"{dk} is not a dict"
        if not all(type(k) is int for k in da.keys()) or not all(type(k) is int for k in db.keys()):
            return False, f"{dk} layer keys must be strict ints"
        if set(da.keys()) != want_l or set(db.keys()) != want_l:
            return False, f"{dk} layer keys mismatch"
        for li in probed_layers:
            ta, tb = da[li], db[li]
            if not isinstance(ta, torch.Tensor) or not isinstance(tb, torch.Tensor):
                return False, f"{dk}[{li}] is not a Tensor"
            if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
                return False, f"{dk}[{li}] tensor mismatch"
            if ta.is_floating_point() and not bool(torch.isfinite(ta).all().item()):
                return False, f"{dk}[{li}] contains non-finite values"
    return True, "ok"


def _compare_bitwise(
    *,
    run_dir: Path,
    ref_dir: Path,
    cfg: dict[str, Any],
    canonical_shapes: dict[str, tuple[int, ...]],
    steps: list[int],
    expected_mode: str | None,
    expected_steps_trusted: int | None,
    expected_init_digest: str | None,
    verify_saved_files: bool,
) -> dict[str, Any]:
    world_size = int(cfg["world_size"])
    probed = [int(x) for x in cfg["model_contract"]["probed_moe_layers"]]
    req_opt = set(steps)
    cand_sum = _read_json_nofollow(run_dir / "run_summary.json")
    ref_sum = _read_json_nofollow(ref_dir / "run_summary.json")

    ref_by, ref_errs = _validate_summary(
        ref_sum, cfg, canonical_shapes, steps,
        expected_mode=expected_mode, expected_steps_trusted=expected_steps_trusted,
        expected_init_digest=expected_init_digest,
        required_optim_steps=req_opt, label="reference",
    )
    if ref_errs:
        raise RuntimeError(f"Reference summary invalid: {ref_errs[:5]}")

    cand_by, cand_errs = _validate_summary(
        cand_sum, cfg, canonical_shapes, steps,
        expected_mode=expected_mode, expected_steps_trusted=expected_steps_trusted or int(ref_sum["expected_steps"]),
        expected_init_digest=expected_init_digest or ref_sum["init_digest"],
        required_optim_steps=req_opt, label="candidate",
    )
    diffs: list[str] = list(cand_errs)
    if cand_sum.get("init_digest") != ref_sum.get("init_digest"):
        diffs.append("init_digest differs from reference")

    for st in steps:
        if st not in cand_by or st not in ref_by:
            continue
        cr, rr = cand_by[st], ref_by[st]
        if cr.get("state_digest") != rr.get("state_digest"):
            diffs.append(f"step{st}: state_digest mismatch")
        if st in req_opt and cr.get("optim_digest") != rr.get("optim_digest"):
            diffs.append(f"step{st}: optim_digest mismatch")
        if cr.get("loss") != rr.get("loss"):
            diffs.append(f"step{st}: loss {cr.get('loss')!r} != {rr.get('loss')!r}")
        if cr.get("grad_norm") != rr.get("grad_norm"):
            diffs.append(f"step{st}: grad_norm {cr.get('grad_norm')!r} != {rr.get('grad_norm')!r}")
        if verify_saved_files:
            sd = _load_state_safetensors(run_dir / f"state_step{st}_after.safetensors", canonical_shapes)
            got_sd_dig = _state_dict_sha256(sd)
            if got_sd_dig != cr.get("state_digest"):
                diffs.append(f"step{st}: saved state_step{st}_after.safetensors digest mismatch vs summary")
            if st in req_opt:
                osd = _load_optim_safetensors(run_dir / f"optim_step{st}_after.safetensors", canonical_shapes, float(st + 1))
                got_od_dig = _optim_dict_sha256(osd)
                if got_od_dig != cr.get("optim_digest"):
                    diffs.append(f"step{st}: saved optim_step{st}_after.safetensors digest mismatch vs summary")
        cw = _load_step_witnesses_by_sample(run_dir, st, world_size)
        rw = _load_step_witnesses_by_sample(ref_dir, st, world_size)
        if set(cw.keys()) != set(rw.keys()):
            diffs.append(f"step{st}: witness sample_idx set mismatch")
        else:
            for sid in sorted(rw.keys()):
                ok_w, msg_w = _witness_records_equal(cw[sid], rw[sid], probed)
                if not ok_w:
                    diffs.append(f"step{st} sample {sid}: {msg_w}")
                    break

    is_bw = len(diffs) == 0
    return {
        "passed": is_bw,
        "bitwise": is_bw,
        "verdict": "bitwise" if is_bw else "non_bitwise",
        "measured_tier": "N0" if is_bw else "N1",
        "steps": steps,
        "required_optim_steps": sorted(req_opt),
        "diffs": diffs[:20],
    }


def _rel_l2_and_cos(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if not bool(torch.isfinite(af).all().item()) or not bool(torch.isfinite(bf).all().item()):
        return float("inf"), float("nan")
    diff_n = float(torch.linalg.vector_norm(af - bf).item())
    a_n = float(torch.linalg.vector_norm(af).item())
    b_n = float(torch.linalg.vector_norm(bf).item())
    rel = diff_n / max(b_n, 1e-12)
    denom = a_n * b_n
    cos = float(torch.dot(af, bf).item() / denom) if denom > 1e-24 else (1.0 if diff_n <= 1e-12 else 0.0)
    return rel, cos


def _compare_vector_dicts(
    cand: dict[str, torch.Tensor],
    ref: dict[str, torch.Tensor],
) -> dict[str, float]:
    diff_sq = 0.0
    cand_sq = 0.0
    ref_sq = 0.0
    dot = 0.0
    for k in sorted(ref.keys()):
        cf = cand[k].to(dtype=torch.float64)
        rf = ref[k].to(dtype=torch.float64)
        if not bool(torch.isfinite(cf).all().item()) or not bool(torch.isfinite(rf).all().item()):
            return {"cand_norm": float("nan"), "ref_norm": float("nan"), "norm_rel_diff": float("inf"), "rel_l2": float("inf"), "cosine": float("nan")}
        d = cf - rf
        diff_sq += float((d * d).sum().item())
        cand_sq += float((cf * cf).sum().item())
        ref_sq += float((rf * rf).sum().item())
        dot += float((cf * rf).sum().item())
    if not all(math.isfinite(x) for x in (diff_sq, cand_sq, ref_sq, dot)):
        return {"cand_norm": float("nan"), "ref_norm": float("nan"), "norm_rel_diff": float("inf"), "rel_l2": float("inf"), "cosine": float("nan")}
    diff_n = math.sqrt(max(0.0, diff_sq))
    cand_n = math.sqrt(max(0.0, cand_sq))
    ref_n = math.sqrt(max(0.0, ref_sq))
    rel_l2 = diff_n / max(ref_n, 1e-12)
    norm_rel = abs(cand_n - ref_n) / max(ref_n, 1e-12)
    cos = dot / (cand_n * ref_n) if (cand_n * ref_n) > 1e-24 else (1.0 if diff_n <= 1e-12 else 0.0)
    return {"cand_norm": cand_n, "ref_norm": ref_n, "norm_rel_diff": norm_rel, "rel_l2": rel_l2, "cosine": cos}


def _set_lora_weights(param_by_name: dict[str, torch.nn.Parameter], state_cpu: dict[str, torch.Tensor], device: torch.device) -> None:
    with torch.no_grad():
        for k, p in param_by_name.items():
            p.copy_(state_cpu[k].to(device=device, dtype=torch.float32))


def _load_fixture_init_verified(fixture_dir: Path, canonical_shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
    man = _read_json_nofollow(fixture_dir / "fixture_manifest.json")
    if not isinstance(man, dict) or set(man.keys()) != {"init_lora.safetensors"}:
        raise RuntimeError(f"Unexpected fixture_manifest.json contents: {man!r}")
    p = fixture_dir / "init_lora.safetensors"
    got_sha = _sha256_file_nofollow(p, _MAX_STATE_BYTES)
    if got_sha != str(man["init_lora.safetensors"]):
        raise RuntimeError("fixture init_lora.safetensors SHA-256 mismatch vs fixture_manifest.json")
    return _load_state_safetensors(p, canonical_shapes, expected_format="lingbot_moe_fixture_lora_f32@1")


def _run_full_replay(
    *,
    run_dir: Path,
    data_json: Path,
    cfg: dict[str, Any],
    canonical_shapes: dict[str, tuple[int, ...]],
    steps: list[int],
    expected_mode: str,
    expected_steps_trusted: int | None,
    strict_contiguous: bool,
    init_state_cpu: dict[str, torch.Tensor],
    extra_init_digest: str | None,
    ref_dir: Path | None,
    gbs_override: int | None,
) -> dict[str, Any]:
    mc = cfg["model_contract"]
    ta = cfg["train_args"]
    th = cfg["thresholds"]
    world_size = int(cfg["world_size"])
    depth = int(mc["depth"])
    num_experts = int(mc["num_experts"])
    top_k = int(mc["num_experts_per_tok"])
    probed = [int(x) for x in mc["probed_moe_layers"]]
    proj_dim = int(mc["witness_proj_dim"])
    seed = int(ta["seed"])
    t_min = int(ta["timestep_id_min"])
    t_max = int(ta["timestep_id_max"])
    gbs = int(gbs_override if gbs_override is not None else ta["global_batch_size"])
    req_opt = set(steps)

    if strict_contiguous and steps != list(range(len(steps))):
        raise CandidateArtifactError(f"--strict-contiguous requires steps 0..k-1, got {steps}")
    allowed_before = set() if strict_contiguous else {s for s in steps if s > 0 and (s - 1) not in steps}
    before_errs = _reject_unsolicited_before_files(run_dir, allowed_before)
    if before_errs:
        return {"passed": False, "candidate_failed": True, "verdict": "incorrect", "measured_tier": "N1", "failures": before_errs}

    expected_init_digest = _state_dict_sha256(init_state_cpu)
    if extra_init_digest is not None and extra_init_digest != expected_init_digest:
        raise RuntimeError(f"init-digest-from ({extra_init_digest[:16]}) disagrees with canonical init ({expected_init_digest[:16]})")

    cand_sum = _read_json_nofollow(run_dir / "run_summary.json")
    cand_by, sum_errs = _validate_summary(
        cand_sum, cfg, canonical_shapes, steps,
        expected_mode=expected_mode, expected_steps_trusted=expected_steps_trusted,
        expected_init_digest=expected_init_digest,
        required_optim_steps=req_opt, label="candidate",
    )
    if sum_errs:
        return {"passed": False, "candidate_failed": True, "verdict": "incorrect", "measured_tier": "N1", "failures": sum_errs[:32]}

    # Attempt Tier N0 bitwise match when reference record directory is provided.
    n0_note: str | None = None
    if ref_dir is not None and (ref_dir / "run_summary.json").is_file():
        bw = _compare_bitwise(
            run_dir=run_dir, ref_dir=ref_dir, cfg=cfg, canonical_shapes=canonical_shapes,
            steps=steps, expected_mode=expected_mode, expected_steps_trusted=expected_steps_trusted,
            expected_init_digest=expected_init_digest,
            verify_saved_files=True,
        )
        if bw["bitwise"]:
            return bw
        n0_note = f"N0 non-bitwise ({'; '.join(bw['diffs'][:3])}); proceeding to independent N1 GPU replay"

    samples_meta: list[dict[str, Any]] = json.loads(data_json.read_text(encoding="utf-8"))
    data_dir = data_json.parent
    need_n = (max(steps) + 1) * gbs
    if len(samples_meta) < need_n:
        raise RuntimeError(f"{data_json} has {len(samples_meta)} samples, need {need_n}")

    # Avoid 96+ thread OpenMP spin-wait thrashing on CPU witness/state ops in multi-socket hosts.
    torch.set_num_threads(4)
    # Load immutable base LingBotVideoDiT directly on cuda:0 under reference code.
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    # Match the deterministic IEEE FP32 router matmul policy of train_lingbot_moe_lora.py.
    allow_tf32 = bool(ta.get("allow_tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32

    model_dir = Path(_expand(str(ta["model_dir"])))
    dit = load_base_lingbot_dit(model_dir, device=device, dtype=torch.bfloat16)
    named_trainable = attach_lora_adapters(dit, rank=int(ta["lora_rank"]), alpha=float(ta["lora_alpha"]), seed=seed)
    param_by_name = dict(named_trainable)
    trainable_params = [p for _, p in named_trainable]
    ex_opt = cfg["exact_optimizer"]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(ex_opt["lr"]),
        betas=(float(ex_opt["betas"][0]), float(ex_opt["betas"][1])),
        eps=float(ex_opt["eps"]),
        weight_decay=float(ex_opt["weight_decay"]),
        foreach=False,
        fused=False,
    )
    scheduler = FlowMatchScheduler(template="LingBot-Video")
    scheduler.set_timesteps(1000, training=True)

    capture: dict[str, Any] = {"active": False, "step": 0, "sid": 0, "router": {}, "moe_proj": {}}
    handles = []
    for li in probed:
        blk = dit.blocks[li]

        def _mk_r(layer_idx: int):
            def _h(_m, _inp, out):
                if capture["active"] and layer_idx not in capture["router"]:
                    ti, ts = out
                    capture["router"][layer_idx] = (ti.detach().to(torch.uint8), ts.detach().to(torch.bfloat16))
            return _h

        def _mk_f(layer_idx: int):
            def _h(_m, _inp, out):
                if capture["active"] and layer_idx not in capture["moe_proj"]:
                    flat = out.detach().reshape(-1, out.shape[-1]).to(torch.bfloat16)
                    proj = make_layer_proj_matrix(
                        seed, capture["step"], capture["sid"], layer_idx,
                        hidden_size=flat.shape[-1], proj_dim=proj_dim,
                    ).to(device=flat.device, dtype=torch.bfloat16)
                    capture["moe_proj"][layer_idx] = torch.matmul(flat, proj).to(torch.bfloat16)
            return _h

        handles.append(blk.ffn.router.register_forward_hook(_mk_r(li)))
        handles.append(blk.ffn.register_forward_hook(_mk_f(li)))

    failures: list[str] = []
    step_reports: list[dict[str, Any]] = []
    prev_state_cpu: dict[str, torch.Tensor] | None = None
    cur_state_cpu: dict[str, torch.Tensor] | None = None
    cur_opt_cpu: dict[str, dict[str, Any]] | None = None

    try:
        with ExitStack() as stack:
            shards: dict[str, Any] = {}
            for s in steps:
                for row in samples_meta[s * gbs : (s + 1) * gbs]:
                    sh = str(row["shard"])
                    if sh not in shards:
                        shards[sh] = stack.enter_context(safe_open(str(data_dir / sh), framework="pt", device="cpu"))

            for s_pos, st in enumerate(steps):
                t_step0 = time.monotonic()
                row_sum = cand_by[st]
                contiguous_from_prev = (
                    s_pos > 0
                    and steps[s_pos - 1] == st - 1
                    and cur_state_cpu is not None
                    and cur_opt_cpu is not None
                )
                if st == 0:
                    w_before_cpu = {k: v.clone() for k, v in init_state_cpu.items()}
                    _set_lora_weights(param_by_name, w_before_cpu, device)
                    optimizer.state.clear()
                elif contiguous_from_prev:
                    assert cur_state_cpu is not None and cur_opt_cpu is not None
                    # Verified inductive step-chaining: advance from the immediately preceding step's
                    # SHA-256-verified and threshold-audited (state, AdamW moments) so tiny backward
                    # atomic rounding flips do not bifurcate through 48 discrete top-8 MoE layers.
                    w_before_cpu = cur_state_cpu
                    _set_lora_weights(param_by_name, w_before_cpu, device)
                    optimizer.state.clear()
                    for k, p in param_by_name.items():
                        optimizer.state[p] = {
                            "step": torch.tensor(float(cur_opt_cpu[k]["step"]), dtype=torch.float32),
                            "exp_avg": cur_opt_cpu[k]["exp_avg"].to(device=device, dtype=torch.float32),
                            "exp_avg_sq": cur_opt_cpu[k]["exp_avg_sq"].to(device=device, dtype=torch.float32),
                        }
                else:
                    w_before_cpu = _load_state_safetensors(run_dir / f"state_step{st}_before.safetensors", canonical_shapes)
                    opt_before = _load_optim_safetensors(run_dir / f"optim_step{st}_before.safetensors", canonical_shapes, float(st))
                    _set_lora_weights(param_by_name, w_before_cpu, device)
                    optimizer.state.clear()
                    for k, p in param_by_name.items():
                        optimizer.state[p] = {
                            "step": torch.tensor(float(opt_before[k]["step"]), dtype=torch.float32),
                            "exp_avg": opt_before[k]["exp_avg"].to(device=device, dtype=torch.float32),
                            "exp_avg_sq": opt_before[k]["exp_avg_sq"].to(device=device, dtype=torch.float32),
                        }

                cand_witnesses = _load_step_witnesses_by_sample(run_dir, st, world_size)
                step_rows = samples_meta[st * gbs : (st + 1) * gbs]
                want_sids = [int(r["sample_idx"]) for r in step_rows]
                if set(cand_witnesses.keys()) != set(want_sids):
                    failures.append(f"step{st}: witness sample_idx mismatch (got {sorted(cand_witnesses.keys())}, want {sorted(want_sids)})")
                    continue

                # Probe freshness on both the first long clip and first short clip for step >= 1 (common ref_cur scale).
                # Keep CPU reference stale tensors strictly outside `freshness_info` so JSON serialization can never fail on early continue.
                freshness_info: dict[str, Any] | None = None
                stale_preds_store: dict[tuple[int, str], torch.Tensor] = {}
                if st >= 1:
                    probe_indices = [0] + ([gbs // 2] if gbs >= 2 and (gbs // 2) < len(step_rows) else [])
                    stale_checks: list[tuple[str, dict[str, torch.Tensor]]] = [("init", init_state_cpu)]
                    if prev_state_cpu is not None and st >= 2:
                        stale_checks.append(("prev", prev_state_cpu))
                    freshness_info = {"probes": {}, "discriminating_anchors": 0}
                    capture["active"] = False
                    with torch.no_grad():
                        for pi in probe_indices:
                            f_row = step_rows[pi]
                            f_sid = int(f_row["sample_idx"])
                            f_cw = cand_witnesses[f_sid]
                            f_lat_shape = tuple(int(x) for x in f_row["latent_shape"])
                            raw_cp = f_cw.get("model_pred")
                            if not isinstance(raw_cp, torch.Tensor) or raw_cp.dtype != torch.bfloat16 or tuple(raw_cp.shape) != (1, *f_lat_shape):
                                raise CandidateArtifactError(f"step{st}.s{f_sid}: invalid model_pred tensor for freshness check")
                            f_fh = shards[str(f_row["shard"])]
                            f_clean = f_fh.get_tensor(f_row["latent_key"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                            f_ctx = f_fh.get_tensor(f_row["context_key"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                            f_mask = torch.ones((1, int(f_ctx.shape[1])), device=device, dtype=torch.long)
                            f_tid = sample_timestep_id(seed, st, f_sid, t_min, t_max)
                            f_ts = scheduler.timesteps[f_tid : f_tid + 1].to(dtype=torch.bfloat16, device=device)
                            f_sig = float(scheduler.sigmas[f_tid].item())
                            f_noise = sample_initial_noise(seed, st, f_sid, f_lat_shape).to(device=device, dtype=torch.bfloat16)
                            f_noisy = ((1.0 - f_sig) * f_clean + f_sig * f_noise).to(torch.bfloat16)
                            c_pred_f = raw_cp.to(device=device, dtype=torch.float32)
                            anchors_map: dict[str, Any] = {}
                            for aname, astate in stale_checks:
                                _set_lora_weights(param_by_name, astate, device)
                                apred = dit(
                                    hidden_states=f_noisy, timestep=f_ts,
                                    encoder_hidden_states=f_ctx, encoder_attention_mask=f_mask,
                                    use_gradient_checkpointing=False,
                                )
                                stale_preds_store[(f_sid, aname)] = apred.detach().cpu()
                                anchors_map[aname] = {
                                    "diff_cand_vs_stale": float(torch.linalg.vector_norm(c_pred_f.reshape(-1) - apred.float().reshape(-1)).item()),
                                }
                            freshness_info["probes"][f_sid] = anchors_map
                            del f_clean, f_ctx, f_mask, f_noise, f_noisy, c_pred_f
                    _set_lora_weights(param_by_name, w_before_cpu, device)

                optimizer.zero_grad(set_to_none=True)
                ref_loss_sum = 0.0
                cand_sample_losses: list[float] = []
                min_ov_l0 = 1.0
                min_ov_all = 1.0
                max_score_rel = 0.0
                max_unmatched_frac = 0.0
                max_row_sum_err = 0.0
                max_proj_rel = 0.0
                min_proj_cos = 1.0
                pred_rels: list[float] = []
                min_pred_cos = 1.0
                max_sample_loss_rel = 0.0
                max_sample_loss_self_err = 0.0

                for row in step_rows:
                    sid = int(row["sample_idx"])
                    cw = cand_witnesses[sid]
                    lat_shape = tuple(int(x) for x in row["latent_shape"])
                    t_len = int(row["text_len"])
                    vid_tok = int(row["video_tokens"])
                    seq_len = vid_tok + t_len

                    for mk in ("num_frames", "height", "width", "text_len"):
                        if _as_strict_int(cw.get(mk), f"step{st}.s{sid}.{mk}") != int(row[mk]):
                            failures.append(f"step{st}.s{sid}: metadata {mk}={cw.get(mk)} != {row[mk]}")

                    tid = sample_timestep_id(seed, st, sid, t_min, t_max)
                    if _as_strict_int(cw.get("timestep_id"), f"step{st}.s{sid}.timestep_id") != tid:
                        failures.append(f"step{st}.s{sid}: timestep_id={cw.get('timestep_id')} != {tid}")
                    ref_ts_t = scheduler.timesteps[tid : tid + 1].to(dtype=torch.bfloat16, device=device)
                    ref_ts_val = float(ref_ts_t.float().item())
                    cand_ts_val = _as_finite_float(cw.get("timestep"), f"step{st}.s{sid}.timestep")
                    if not math.isclose(cand_ts_val, ref_ts_val, rel_tol=1e-3, abs_tol=1e-3):
                        failures.append(f"step{st}.s{sid}: timestep={cand_ts_val} != {ref_ts_val}")
                    ref_sig = float(scheduler.sigmas[tid].item())
                    ref_tw = float(scheduler.linear_timesteps_weights[tid].item())
                    cand_tw = _as_finite_float(cw.get("loss_weight"), f"step{st}.s{sid}.loss_weight")
                    if not math.isclose(cand_tw, ref_tw, rel_tol=1e-5, abs_tol=1e-6):
                        failures.append(f"step{st}.s{sid}: loss_weight={cand_tw} != {ref_tw}")

                    ref_noise_cpu = sample_initial_noise(seed, st, sid, lat_shape)
                    cand_noise = cw.get("initial_noise")
                    if not isinstance(cand_noise, torch.Tensor) or cand_noise.dtype != torch.bfloat16 or not torch.equal(cand_noise, ref_noise_cpu):
                        failures.append(f"step{st}.s{sid}: initial_noise dtype/value mismatch")
                        continue

                    cand_pred = cw.get("model_pred")
                    want_pred_shape = (1, *lat_shape)
                    if not isinstance(cand_pred, torch.Tensor) or cand_pred.dtype != torch.bfloat16 or tuple(cand_pred.shape) != want_pred_shape:
                        failures.append(f"step{st}.s{sid}: model_pred dtype/shape invalid")
                        continue

                    fh = shards[str(row["shard"])]
                    clean_lat = fh.get_tensor(row["latent_key"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    ctx = fh.get_tensor(row["context_key"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    enc_mask = torch.ones((1, t_len), device=device, dtype=torch.long)
                    noise = ref_noise_cpu.to(device=device, dtype=torch.bfloat16)
                    noisy_lat = ((1.0 - ref_sig) * clean_lat + ref_sig * noise).to(torch.bfloat16)
                    target = (noise - clean_lat).to(torch.bfloat16)

                    capture["active"] = True
                    capture["step"] = st
                    capture["sid"] = sid
                    capture["router"] = {}
                    capture["moe_proj"] = {}
                    ref_pred = dit(
                        hidden_states=noisy_lat,
                        timestep=ref_ts_t,
                        encoder_hidden_states=ctx,
                        encoder_attention_mask=enc_mask,
                        use_gradient_checkpointing=bool(ta.get("use_gradient_checkpointing", True)),
                    )
                    capture["active"] = False

                    ref_mse = F.mse_loss(ref_pred.float(), target.float())
                    ref_sloss = ref_mse * ref_tw
                    (ref_sloss / float(gbs)).backward()
                    ref_sloss_val = float(ref_sloss.detach().item())
                    ref_loss_sum += ref_sloss_val

                    cand_pred_g = cand_pred.to(device=device)
                    p_rel, p_cos = _rel_l2_and_cos(cand_pred_g, ref_pred.detach())
                    pred_rels.append(p_rel)
                    min_pred_cos = min(min_pred_cos, p_cos) if math.isfinite(p_cos) else float("nan")
                    if not _check_le(p_rel, float(th["model_pred_rel_l2_max"])):
                        failures.append(f"step{st}.s{sid}: model_pred rel_l2={p_rel:.5f} > {th['model_pred_rel_l2_max']}")
                    if not _check_ge(p_cos, float(th["model_pred_cosine_min"])):
                        failures.append(f"step{st}.s{sid}: model_pred cosine={p_cos:.6f} < {th['model_pred_cosine_min']}")

                    cand_sloss = _as_finite_float(cw.get("sample_loss"), f"step{st}.s{sid}.sample_loss")
                    if cand_sloss < 0.0:
                        failures.append(f"step{st}.s{sid}: negative sample_loss={cand_sloss}")
                    cand_sample_losses.append(cand_sloss)
                    self_sloss = float((F.mse_loss(cand_pred_g.float(), target.float()) * ref_tw).item())
                    self_err = abs(cand_sloss - self_sloss) / max(abs(self_sloss), 1e-6)
                    max_sample_loss_self_err = max(max_sample_loss_self_err, self_err)
                    if not _check_le(self_err, 5e-3):
                        failures.append(f"step{st}.s{sid}: sample_loss={cand_sloss:.6f} inconsistent with model_pred MSE*w={self_sloss:.6f}")
                    sl_rel = abs(cand_sloss - ref_sloss_val) / max(abs(ref_sloss_val), 1e-6)
                    max_sample_loss_rel = max(max_sample_loss_rel, sl_rel)
                    if "sample_loss_rel_max" in th and not _check_le(sl_rel, float(th["sample_loss_rel_max"])):
                        failures.append(f"step{st}.s{sid}: sample_loss rel_diff={sl_rel:.5f} > {th['sample_loss_rel_max']}")

                    # Freshness check evaluation using common ref_cur norm denominator.
                    if freshness_info is not None and sid in freshness_info["probes"]:
                        ref_cur_d = ref_pred.detach().float().reshape(-1)
                        ref_cur_n = max(float(torch.linalg.vector_norm(ref_cur_d).item()), 1e-12)
                        for aname, ainfo in freshness_info["probes"][sid].items():
                            stale_pred = stale_preds_store.pop((sid, aname)).to(device=device, dtype=torch.float32).reshape(-1)
                            delta_ref = float(torch.linalg.vector_norm(ref_cur_d - stale_pred).item()) / ref_cur_n
                            err_cur = p_rel
                            err_stale = float(ainfo.pop("diff_cand_vs_stale")) / ref_cur_n
                            ratio = err_cur / max(err_stale, 1e-12)
                            ainfo["ref_pred_shift_vs_stale"] = delta_ref
                            ainfo["err_cand_vs_cur"] = err_cur
                            ainfo["err_cand_vs_stale"] = err_stale
                            ainfo["margin_ratio"] = ratio
                            if delta_ref >= float(th["stale_policy_min_update_norm"]):
                                freshness_info["discriminating_anchors"] += 1
                                if not _check_le(ratio, float(th["stale_policy_margin_ratio"])):
                                    failures.append(
                                        f"step{st}.s{sid}: stale LoRA anchor '{aname}' failed freshness "
                                        f"(err_cur={err_cur:.6f}, err_stale={err_stale:.6f}, ratio={ratio:.4f} > {th['stale_policy_margin_ratio']})"
                                    )
                            del stale_pred

                    # Verify the 6 probed sparse MoE layers.
                    c_ridx_map = cw.get("router_top_indices")
                    c_rsc_map = cw.get("router_top_scores")
                    c_mproj_map = cw.get("moe_out_proj")
                    want_lset = set(probed)
                    if not (
                        isinstance(c_ridx_map, dict)
                        and isinstance(c_rsc_map, dict)
                        and isinstance(c_mproj_map, dict)
                        and set(c_ridx_map.keys()) == want_lset
                        and set(c_rsc_map.keys()) == want_lset
                        and set(c_mproj_map.keys()) == want_lset
                    ):
                        failures.append(f"step{st}.s{sid}: probed MoE witness dict layer keys mismatch")
                        continue

                    for li in probed:
                        ci = c_ridx_map[li]
                        cs = c_rsc_map[li]
                        cp = c_mproj_map[li]
                        if not isinstance(ci, torch.Tensor) or ci.dtype != torch.uint8 or tuple(ci.shape) != (seq_len, top_k):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_indices dtype/shape invalid")
                            continue
                        if not isinstance(cs, torch.Tensor) or cs.dtype != torch.bfloat16 or tuple(cs.shape) != (seq_len, top_k):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_scores dtype/shape invalid")
                            continue
                        if not isinstance(cp, torch.Tensor) or cp.dtype != torch.bfloat16 or tuple(cp.shape) != (seq_len, proj_dim):
                            failures.append(f"step{st}.s{sid}.L{li}: moe_out_proj dtype/shape invalid")
                            continue
                        ci_g = ci.to(device=device, dtype=torch.int16)
                        if bool((ci_g >= num_experts).any().item()):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_indices contains expert id >= {num_experts}")
                            continue
                        ci_sorted = torch.sort(ci_g, dim=-1).values
                        if not bool((ci_sorted[:, 1:] > ci_sorted[:, :-1]).all().item()):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_indices contains duplicate expert ids")
                            continue
                        ri_g, rs_g = capture["router"][li]
                        ri_i16 = ri_g.to(dtype=torch.int16)
                        match = ci_g.unsqueeze(2) == ri_i16.unsqueeze(1)  # (S, K, K)
                        ov = float(match.any(dim=2).float().mean().item())
                        min_ov_all = min(min_ov_all, ov)
                        if li == probed[0]:
                            min_ov_l0 = min(min_ov_l0, ov)
                            if not _check_ge(ov, float(th["router_topk_overlap_layer0_min"])):
                                failures.append(f"step{st}.s{sid}.L{li}: router_topk_overlap={ov:.5f} < {th['router_topk_overlap_layer0_min']}")
                        elif not _check_ge(ov, float(th["router_topk_overlap_min"])):
                            failures.append(f"step{st}.s{sid}.L{li}: router_topk_overlap={ov:.5f} < {th['router_topk_overlap_min']}")

                        cs_f = cs.to(device=device, dtype=torch.float32)
                        rs_f = rs_g.to(dtype=torch.float32)
                        if not bool(torch.isfinite(cs_f).all().item()):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_scores has NaN/Inf")
                            continue
                        if bool((cs_f < 0.0).any().item()):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_scores contains negative weights")
                            continue
                        row_sum_err = float((cs_f.sum(dim=-1) - rs_f.sum(dim=-1)).abs().max().item())
                        max_row_sum_err = max(max_row_sum_err, row_sum_err)
                        if "router_row_sum_abs_max" in th and not _check_le(row_sum_err, float(th["router_row_sum_abs_max"])):
                            failures.append(f"step{st}.s{sid}.L{li}: router_top_scores row-sum max err={row_sum_err:.5f} > {th['router_row_sum_abs_max']}")
                        # Compare expert scores aligned strictly by expert index on intersecting pairs, plus bound unmatched mass.
                        mf = match.to(dtype=torch.float32)
                        c_aligned = cs_f.unsqueeze(2) * mf
                        r_aligned = rs_f.unsqueeze(1) * mf
                        sc_diff_n = float(torch.linalg.vector_norm(c_aligned - r_aligned).item())
                        sc_ref_n = float(torch.linalg.vector_norm(r_aligned).item())
                        sc_rel = sc_diff_n / max(sc_ref_n, 1e-12)
                        max_score_rel = max(max_score_rel, sc_rel)
                        if not _check_le(sc_rel, float(th["router_score_rel_l2_max"])):
                            failures.append(f"step{st}.s{sid}.L{li}: router_score_rel_l2={sc_rel:.5f} > {th['router_score_rel_l2_max']}")
                        unmatched_c = float(cs_f[~match.any(dim=2)].sum().item())
                        unmatched_r = float(rs_f[~match.any(dim=1)].sum().item())
                        tot_mass_r = max(float(rs_f.sum().item()), 1e-12)
                        unmatched_frac = max(unmatched_c, unmatched_r) / tot_mass_r
                        max_unmatched_frac = max(max_unmatched_frac, unmatched_frac)
                        if "router_unmatched_score_frac_max" in th and not _check_le(unmatched_frac, float(th["router_unmatched_score_frac_max"])):
                            failures.append(f"step{st}.s{sid}.L{li}: router unmatched score mass frac={unmatched_frac:.5f} > {th['router_unmatched_score_frac_max']}")

                        rp_g = capture["moe_proj"][li]
                        pr_rel, pr_cos = _rel_l2_and_cos(cp.to(device=device), rp_g)
                        max_proj_rel = max(max_proj_rel, pr_rel)
                        min_proj_cos = min(min_proj_cos, pr_cos) if math.isfinite(pr_cos) else float("nan")
                        if not _check_le(pr_rel, float(th["moe_proj_rel_l2_max"])):
                            failures.append(f"step{st}.s{sid}.L{li}: moe_proj rel_l2={pr_rel:.5f} > {th['moe_proj_rel_l2_max']}")
                        if not _check_ge(pr_cos, float(th["moe_proj_cosine_min"])):
                            failures.append(f"step{st}.s{sid}.L{li}: moe_proj cosine={pr_cos:.6f} < {th['moe_proj_cosine_min']}")

                    del clean_lat, ctx, enc_mask, noise, noisy_lat, target, ref_pred, cand_pred_g

                mean_pred_rel = sum(pred_rels) / len(pred_rels) if pred_rels else float("inf")
                if pred_rels and not _check_le(mean_pred_rel, float(th["model_pred_rel_l2_mean"])):
                    failures.append(f"step{st}: mean model_pred rel_l2={mean_pred_rel:.5f} > {th['model_pred_rel_l2_mean']}")

                for p in trainable_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p, dtype=torch.float32)
                ref_loss = ref_loss_sum / float(gbs)
                ref_gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(ta["max_grad_norm"])).float().item())
                optimizer.step()

                cand_loss = _as_finite_float(row_sum["loss"], f"step{st}.loss")
                cand_gnorm = _as_finite_float(row_sum["grad_norm"], f"step{st}.grad_norm")
                if len(cand_sample_losses) == gbs:
                    mean_cand_sl = sum(cand_sample_losses) / float(gbs)
                    reconcile_err = abs(cand_loss - mean_cand_sl)
                    if not _check_le(reconcile_err, max(1e-5, 2e-4 * abs(mean_cand_sl))):
                        failures.append(f"step{st}: reported loss={cand_loss:.6f} disagrees with mean witness sample_loss={mean_cand_sl:.6f}")
                loss_abs = abs(cand_loss - ref_loss)
                loss_rel = loss_abs / max(abs(ref_loss), 1e-8)
                if not (_check_le(loss_rel, float(th["train_loss_rel_max"])) or _check_le(loss_abs, float(th["train_loss_abs_max"]))):
                    failures.append(f"step{st}: loss={cand_loss:.6f} vs ref={ref_loss:.6f} (rel={loss_rel:.5f}, abs={loss_abs:.6f})")
                gn_rel = abs(cand_gnorm - ref_gnorm) / max(abs(ref_gnorm), 1e-8)
                if not _check_le(gn_rel, float(th["train_grad_norm_rel_max"])):
                    failures.append(f"step{st}: grad_norm={cand_gnorm:.6f} vs ref={ref_gnorm:.6f} (rel={gn_rel:.5f} > {th['train_grad_norm_rel_max']})")

                ref_after_cpu = {k: p.detach().cpu().to(torch.float32).clone() for k, p in param_by_name.items()}
                cand_after_cpu = _load_state_safetensors(run_dir / f"state_step{st}_after.safetensors", canonical_shapes)
                got_sd_dig = _state_dict_sha256(cand_after_cpu)
                if got_sd_dig != row_sum["state_digest"]:
                    failures.append(f"step{st}: state_step{st}_after.safetensors sha256 disagrees with summary state_digest")

                cand_delta = {k: cand_after_cpu[k] - w_before_cpu[k] for k in canonical_shapes}
                ref_delta = {k: ref_after_cpu[k] - w_before_cpu[k] for k in canonical_shapes}
                upd = _compare_vector_dicts(cand_delta, ref_delta)
                if not _check_ge(upd["cosine"], float(th["train_update_cosine_min"])):
                    failures.append(f"step{st}: update cosine={upd['cosine']:.6f} < {th['train_update_cosine_min']}")
                if not _check_le(upd["norm_rel_diff"], float(th["train_update_norm_rel_max"])):
                    failures.append(f"step{st}: update norm_rel_diff={upd['norm_rel_diff']:.5f} > {th['train_update_norm_rel_max']}")
                if not _check_le(upd["rel_l2"], float(th["train_update_rel_l2_max"])):
                    failures.append(f"step{st}: update rel_l2={upd['rel_l2']:.5f} > {th['train_update_rel_l2_max']}")

                worst_blk_norm = 0.0
                worst_blk_cos = 1.0
                for bi in range(depth):
                    pfx = f"blocks.{bi}."
                    bkeys = [k for k in canonical_shapes if k.startswith(pfx)]
                    bm = _compare_vector_dicts({k: cand_delta[k] for k in bkeys}, {k: ref_delta[k] for k in bkeys})
                    if bm["ref_norm"] < 1e-10:
                        continue
                    worst_blk_norm = max(worst_blk_norm, bm["norm_rel_diff"])
                    worst_blk_cos = min(worst_blk_cos, bm["cosine"])
                    if not _check_le(bm["norm_rel_diff"], float(th["train_block_norm_rel_max"])):
                        failures.append(f"step{st}.block{bi}: delta norm_rel_diff={bm['norm_rel_diff']:.5f} > {th['train_block_norm_rel_max']}")
                    if not _check_ge(bm["cosine"], float(th["train_block_cosine_min"])):
                        failures.append(f"step{st}.block{bi}: delta cosine={bm['cosine']:.6f} < {th['train_block_cosine_min']}")

                opt_metrics: dict[str, Any] | None = None
                cand_opt: dict[str, dict[str, Any]] | None = None
                if st in req_opt:
                    cand_opt = _load_optim_safetensors(run_dir / f"optim_step{st}_after.safetensors", canonical_shapes, float(st + 1))
                    got_od_dig = _optim_dict_sha256(cand_opt)
                    if got_od_dig != row_sum["optim_digest"]:
                        failures.append(f"step{st}: optim_step{st}_after.safetensors sha256 disagrees with summary optim_digest")
                    ref_m = {k: optimizer.state[param_by_name[k]]["exp_avg"].detach().cpu().to(torch.float32) for k in canonical_shapes}
                    ref_v = {k: optimizer.state[param_by_name[k]]["exp_avg_sq"].detach().cpu().to(torch.float32) for k in canonical_shapes}
                    cm = _compare_vector_dicts({k: cand_opt[k]["exp_avg"] for k in canonical_shapes}, ref_m)
                    cv = _compare_vector_dicts({k: cand_opt[k]["exp_avg_sq"] for k in canonical_shapes}, ref_v)
                    opt_metrics = {"exp_avg": cm, "exp_avg_sq": cv}
                    if not _check_ge(cm["cosine"], float(th["train_adam_m_cosine_min"])):
                        failures.append(f"step{st}: adam_m cosine={cm['cosine']:.6f} < {th['train_adam_m_cosine_min']}")
                    if not _check_le(cm["norm_rel_diff"], float(th["train_adam_m_norm_rel_max"])):
                        failures.append(f"step{st}: adam_m norm_rel_diff={cm['norm_rel_diff']:.5f} > {th['train_adam_m_norm_rel_max']}")
                    if not _check_ge(cv["cosine"], float(th["train_adam_v_cosine_min"])):
                        failures.append(f"step{st}: adam_v cosine={cv['cosine']:.6f} < {th['train_adam_v_cosine_min']}")
                    if not _check_le(cv["norm_rel_diff"], float(th["train_adam_v_norm_rel_max"])):
                        failures.append(f"step{st}: adam_v norm_rel_diff={cv['norm_rel_diff']:.5f} > {th['train_adam_v_norm_rel_max']}")
                    if not _check_le(cv["rel_l2"], float(th["train_adam_v_rel_l2_max"])):
                        failures.append(f"step{st}: adam_v rel_l2={cv['rel_l2']:.5f} > {th['train_adam_v_rel_l2_max']}")

                step_reports.append({
                    "step": st,
                    "cand_loss": cand_loss,
                    "ref_loss": ref_loss,
                    "loss_rel_diff": loss_rel,
                    "max_sample_loss_rel": max_sample_loss_rel,
                    "max_sample_loss_self_err": max_sample_loss_self_err,
                    "cand_grad_norm": cand_gnorm,
                    "ref_grad_norm": ref_gnorm,
                    "grad_norm_rel_diff": gn_rel,
                    "router_topk_overlap_layer0_min": min_ov_l0,
                    "router_topk_overlap_min": min_ov_all,
                    "router_score_rel_l2_max": max_score_rel,
                    "router_unmatched_score_frac_max": max_unmatched_frac,
                    "router_row_sum_abs_max": max_row_sum_err,
                    "moe_proj_rel_l2_max": max_proj_rel,
                    "moe_proj_cosine_min": min_proj_cos,
                    "model_pred_rel_l2_max": max(pred_rels) if pred_rels else None,
                    "model_pred_rel_l2_mean": mean_pred_rel if pred_rels else None,
                    "model_pred_cosine_min": min_pred_cos,
                    "update": upd,
                    "worst_block_norm_rel_diff": worst_blk_norm,
                    "worst_block_cosine": worst_blk_cos,
                    "optimizer": opt_metrics,
                    "freshness": freshness_info,
                })
                if st >= 1 and gbs >= int(ta["global_batch_size"]) and freshness_info is not None:
                    if int(freshness_info.get("discriminating_anchors", 0)) < 1:
                        failures.append(f"step{st}: freshness probe had 0 discriminating anchors")
                prev_state_cpu = w_before_cpu
                cur_state_cpu = cand_after_cpu
                cur_opt_cpu = cand_opt
                print(
                    f"[oracle] step={st} ({time.monotonic() - t_step0:.1f}s) loss_rel={loss_rel:.5f} gn_rel={gn_rel:.5f} "
                    f"ov0={min_ov_l0:.5f} ov={min_ov_all:.5f} proj_rel={max_proj_rel:.5f} pred_max={max(pred_rels) if pred_rels else -1:.5f} "
                    f"upd_cos={upd['cosine']:.6f} upd_nrel={upd['norm_rel_diff']:.5f} failures={len(failures)}",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()

    passed = len(failures) == 0
    return {
        "passed": passed,
        "bitwise": False,
        "verdict": "equivalent" if passed else "incorrect",
        "measured_tier": "N1",
        "audit_scope": "full_contiguous_trajectory" if strict_contiguous else "local_transition",
        "expected_mode": expected_mode,
        "strict_contiguous": strict_contiguous,
        "steps": steps,
        "n0_note": n0_note,
        "peak_oracle_allocated_mib": round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1),
        "step_reports": step_reports,
        "failures": failures[:40],
        "total_failures": len(failures),
    }


def _sanitize_json_numbers(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(_sanitize_json_numbers(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-json", type=Path, required=True)
    ap.add_argument("--mode", choices=("bitwise", "full", "fixture"), required=True)
    ap.add_argument("--expected-mode", type=str, default=None)
    ap.add_argument("--expected-steps", type=int, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, default=None)
    ap.add_argument("--data-json", type=Path, default=None)
    ap.add_argument("--fixture-dir", type=Path, default=None)
    ap.add_argument("--init-digest-from", type=Path, default=None)
    ap.add_argument("--steps", type=str, default="0")
    ap.add_argument("--global-batch-size", type=int, default=None)
    ap.add_argument("--digest-only", action="store_true", default=False)
    ap.add_argument("--strict-contiguous", action="store_true", default=False)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.bench_json.read_text(encoding="utf-8"))
    canonical_shapes = _canonical_lora_shapes(cfg)
    steps = [int(x.strip()) for x in args.steps.split(",") if x.strip()]
    if not steps:
        raise SystemExit("Empty --steps list")

    extra_init_dig: str | None = None
    if args.init_digest_from is not None:
        rs = json.loads(args.init_digest_from.read_text(encoding="utf-8"))
        extra_init_dig = str(rs["init_digest"])

    try:
        if args.mode == "bitwise":
            if args.ref_dir is None:
                raise SystemExit("--mode bitwise requires --ref-dir")
            report = _compare_bitwise(
                run_dir=args.run_dir,
                ref_dir=args.ref_dir,
                cfg=cfg,
                canonical_shapes=canonical_shapes,
                steps=steps,
                expected_mode=args.expected_mode,
                expected_steps_trusted=args.expected_steps,
                expected_init_digest=extra_init_dig,
                verify_saved_files=not args.digest_only,
            )
        elif args.mode == "fixture":
            if args.fixture_dir is None:
                raise SystemExit("--mode fixture requires --fixture-dir")
            data_json = args.data_json or Path(_expand(cfg["assets"]["fixture_json"]))
            fix_init = _load_fixture_init_verified(args.fixture_dir, canonical_shapes)
            report = _run_full_replay(
                run_dir=args.run_dir,
                data_json=data_json,
                cfg=cfg,
                canonical_shapes=canonical_shapes,
                steps=[0],
                expected_mode=args.expected_mode or "fixture_train",
                expected_steps_trusted=args.expected_steps if args.expected_steps is not None else 1,
                strict_contiguous=True,
                init_state_cpu=fix_init,
                extra_init_digest=extra_init_dig,
                ref_dir=args.ref_dir,
                gbs_override=args.global_batch_size,
            )
        else:
            if args.data_json is None:
                raise SystemExit("--mode full requires --data-json")
            init_sd = _build_canonical_init_lora(cfg)
            report = _run_full_replay(
                run_dir=args.run_dir,
                data_json=args.data_json,
                cfg=cfg,
                canonical_shapes=canonical_shapes,
                steps=steps,
                expected_mode=args.expected_mode or "record",
                expected_steps_trusted=args.expected_steps,
                strict_contiguous=bool(args.strict_contiguous),
                init_state_cpu=init_sd,
                extra_init_digest=extra_init_dig,
                ref_dir=args.ref_dir,
                gbs_override=args.global_batch_size,
            )
    except CandidateArtifactError as exc:
        report = {
            "passed": False,
            "bitwise": False,
            "verdict": "incorrect",
            "measured_tier": "N1",
            "candidate_failed": True,
            "failures": [str(exc)],
        }

    _write_json(args.out, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
