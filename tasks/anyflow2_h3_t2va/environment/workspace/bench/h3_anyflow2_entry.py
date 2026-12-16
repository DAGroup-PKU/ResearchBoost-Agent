"""Trusted torchrun launcher shim invoked by `bench.py` for `researchboost/anyflow2_h3_t2va`.

Runs under user `agent` during candidate evaluation while:
  - Sending monotonic step start/end notifications over the root-owned controller
    `AF_UNIX` socket (`SO_PEERCRED`).
  - Wrapping BOTH `optimizer_d` (discriminator) and `optimizer_g` (generator) `AdamW`
    instances independently, enforcing exact `D-step -> G-step` execution order
    (`1` discriminator step followed by `1` generator step per global iteration).
  - Auditing raw BF16/FP32 parameter, gradient, large-buffer, and optimizer-moment
    dtypes across all ranks (forbidding FP8, INT8/quantized, and FP16).
  - Streaming FP32 `gen` and `disc` LoRA tensors (628 tensors / 1,390,542,848 params
    each) and `AdamW` moments one adapter at a time to bound peak VRAM (< 256 MiB extra)
    and peak CPU RSS (~11 GiB on rank 0).
  - Recording per-block optimizer `(||m||_2, ||v||_2)` norms, `min(exp_avg_sq)`, exact
    full-tensor SHA-256 digests on every audited step, and writing flat `safetensors`
    snapshots (`gen_state_*`, `disc_state_*`, `gen_optim_*`, `disc_optim_*`) for steps
    requested by the controller.
  - Copying deferred GPU scalar losses, gradient norms, and per-slot trajectory/mirror/
    DMD/rollout-carry witness tensors to CPU strictly after the controller clock stop ack.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
from typing import Any


def _apply_worker_candidate_env() -> None:
    """Apply validated candidate env vars from root-owned spec.json AFTER privilege drop and BEFORE importing torch."""
    spec_arg = None
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == "--bench-spec" and i + 1 < len(argv):
            spec_arg = argv[i + 1]
            break
        if tok.startswith("--bench-spec="):
            spec_arg = tok.split("=", 1)[1]
            break
    if not spec_arg:
        return
    try:
        spec_obj = json.loads(Path(spec_arg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    cenv = spec_obj.get("candidate_env")
    if not isinstance(cenv, dict):
        return
    blocked = {
        "ASSETS", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HOME", "USER", "LOGNAME",
        "PATH", "PYTHONPATH", "PYTHONNOUSERSITE", "PYTHONSTARTUP", "PYTHONHOME", "TMPDIR",
        "TEMP", "TMP", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "RANK", "LOCAL_RANK",
        "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "GCONV_PATH", "GETCONF_DIR", "HOSTALIASES",
        "LOCALDOMAIN", "LOCPATH", "MALLOC_TRACE", "NIS_PATH", "NLSPATH", "RESOLV_HOST_CONF",
        "RES_OPTIONS",
    }
    blocked_pfx = ("ANYFLOW2_H3_BENCH", "RESEARCHBOOST_", "NVTE_", "TORCHAO_", "LD_")
    for k, v in cenv.items():
        if (
            isinstance(k, str)
            and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k)
            and k not in blocked
            and not any(k.startswith(p) for p in blocked_pfx)
            and isinstance(v, str)
            and "\x00" not in v
            and len(v) <= 4096
        ):
            os.environ[k] = v


_apply_worker_candidate_env()

from safetensors.torch import save_file
import torch
import torch.distributed as dist

_HASH_WORKERS = 8
_LARGE_BUFFER_MIN_BYTES = 65536
_REQUIRED_FP32_MODULES = (
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "teacher_proj_out",
    "teacher_audio_proj_out",
    "rope",
)
_BLOCK_RE = re.compile(r"(?:^|\.)((?:transformer_blocks|refiner_blocks)\.\d+)\.")


def _block_key(name: str) -> str:
    m = _BLOCK_RE.search(name)
    if m:
        return m.group(1)
    if "audio_proj_out" in name:
        return "audio_proj_out"
    if "proj_out" in name:
        return "proj_out"
    return "other"


def _strip_wrapper_prefix(name: str) -> str:
    for pfx in ("_orig_mod.", "module."):
        while name.startswith(pfx):
            name = name[len(pfx) :]
    return name


def _hash_one_tensor_cpu(item: tuple[str, torch.Tensor]) -> tuple[str, str, list[int]]:
    name, t = item
    tc = t.detach().contiguous().cpu().to(torch.float32)
    h = hashlib.sha256()
    if tc.numel() > 0:
        h.update(memoryview(tc.view(torch.uint8).numpy()))
    return name, h.hexdigest(), [int(s) for s in tc.shape]


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> tuple[str, dict[str, list[int]], dict[str, str]]:
    items = [(k, sd[k]) for k in sorted(sd.keys())]
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as ex:
        results = list(ex.map(_hash_one_tensor_cpu, items))
    master = hashlib.sha256()
    shapes: dict[str, list[int]] = {}
    per_tensor: dict[str, str] = {}
    for name, thash, shp in results:
        master.update(
            name.encode("utf-8")
            + b"\0"
            + ",".join(str(x) for x in shp).encode("ascii")
            + b"\0"
            + thash.encode("ascii")
            + b"\n"
        )
        shapes[name] = shp
        per_tensor[name] = thash
    return master.hexdigest(), shapes, per_tensor


def _save_state_safetensors(path: Path, sd: dict[str, torch.Tensor], adapter: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    out = {k: sd[k].detach().contiguous().cpu().to(torch.float32) for k in sorted(sd.keys())}
    save_file(out, str(tmp), metadata={"format": "anyflow2_h3_state_f32@1", "adapter": adapter})
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _save_optim_safetensors(path: Path, flat: dict[str, torch.Tensor], steps_map: dict[str, float], adapter: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    save_file(
        flat,
        str(tmp),
        metadata={
            "format": "anyflow2_h3_optim_f32@1",
            "adapter": adapter,
            "steps_json": json.dumps(steps_map, sort_keys=True),
        },
    )
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _dtensor_meta(t: torch.Tensor) -> tuple[bool, Any, Any, Any, Any, Any]:
    if not hasattr(t, "full_tensor"):
        return False, None, None, None, None, None
    dm = getattr(t, "device_mesh", None)
    if dm is not None:
        mesh_ranks = tuple(int(x) for x in dm.mesh.reshape(-1).tolist())
        mesh_shape = tuple(int(s) for s in dm.mesh.shape)
        dev_type = str(getattr(dm, "device_type", ""))
        dim_names = tuple(str(n) for n in dm.mesh_dim_names) if getattr(dm, "mesh_dim_names", None) is not None else None
    else:
        mesh_ranks = mesh_shape = dev_type = dim_names = None
    placements = tuple(str(pl) for pl in t.placements) if hasattr(t, "placements") else None
    return True, dev_type, mesh_shape, dim_names, mesh_ranks, placements


def _classify_adapter(name: str) -> str:
    has_gen = ".gen." in name
    has_disc = ".disc." in name
    if has_gen == has_disc:
        raise RuntimeError(f"Trainable parameter must belong exclusively to 'gen' or 'disc': {name}")
    return "gen" if has_gen else "disc"


def _inspect_dtypes_and_frozen(
    model: torch.nn.Module,
    world_size: int,
) -> tuple[list[str], list[str], list[str], int, dict[str, dict[str, torch.nn.Parameter]], dict[str, list[str]], bool, bool]:
    trainable_dtypes: set[str] = set()
    frozen_dtypes: set[str] = set()
    buf_dtypes: set[str] = set()
    fp32_mod_sets: dict[str, set[str]] = {}
    req_fp32 = set(_REQUIRED_FP32_MODULES)
    by_adapter: dict[str, dict[str, torch.nn.Parameter]] = {"gen": {}, "disc": {}}
    frozen_local = 0
    for raw_name, p in model.named_parameters():
        name = _strip_wrapper_prefix(raw_name)
        rel = name[len("base_model.model.") :] if name.startswith("base_model.model.") else name
        top = rel.split(".", 1)[0]
        rd = str(p.dtype)
        if top in req_fp32:
            fp32_mod_sets.setdefault(top, set()).add(rd)
        if p.requires_grad:
            trainable_dtypes.add(rd)
            ad = _classify_adapter(name)
            if name in by_adapter[ad]:
                raise RuntimeError(f"Duplicate normalized trainable parameter name: {name}")
            by_adapter[ad][name] = p
        else:
            frozen_dtypes.add(rd)
            # Count local stored elements so sum across ranks equals true sharded frozen volume.
            loc = p._local_tensor if hasattr(p, "_local_tensor") else p  # type: ignore[attr-defined]
            frozen_local += int(loc.numel())

    for raw_name, b in model.named_buffers():
        bname = _strip_wrapper_prefix(raw_name)
        rel = bname[len("base_model.model.") :] if bname.startswith("base_model.model.") else bname
        top = rel.split(".", 1)[0]
        bd = str(b.dtype)
        if top in req_fp32:
            fp32_mod_sets.setdefault(top, set()).add(bd)
        nbytes = int(b.numel()) * int(b.element_size())
        if bd != "torch.uint8" or nbytes >= _LARGE_BUFFER_MIN_BYTES:
            buf_dtypes.add(bd)

    tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    if dist.is_initialized() and world_size > 1:
        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(
            gathered,
            (
                sorted(trainable_dtypes),
                sorted(frozen_dtypes),
                sorted(buf_dtypes),
                frozen_local,
                {k: sorted(v) for k, v in fp32_mod_sets.items()},
                tf32_mm,
                tf32_cudnn,
            ),
        )
        for td, fd, bd, _, fm, tmm, tcd in gathered:
            trainable_dtypes.update(td)
            frozen_dtypes.update(fd)
            buf_dtypes.update(bd)
            for mk, mds in fm.items():
                fp32_mod_sets.setdefault(mk, set()).update(mds)
            tf32_mm = tf32_mm or bool(tmm)
            tf32_cudnn = tf32_cudnn or bool(tcd)
        frozen_total = sum(int(x[3]) for x in gathered)
    else:
        frozen_total = frozen_local
    fp32_mod_dtypes = {k: sorted(v) for k, v in sorted(fp32_mod_sets.items())}
    return sorted(trainable_dtypes), sorted(frozen_dtypes), sorted(buf_dtypes), frozen_total, by_adapter, fp32_mod_dtypes, tf32_mm, tf32_cudnn


def _sha256_tensor_bytes(cpu_t: torch.Tensor) -> str:
    h = hashlib.sha256()
    if cpu_t.numel() > 0:
        h.update(memoryview(cpu_t.view(torch.uint8).numpy()))
    return h.hexdigest()


def _collect_adapter_state(
    named_params: dict[str, torch.nn.Parameter],
    adapter: str,
    rank: int,
    world_size: int,
    device: torch.device,
    *,
    save_path: Path | None,
    want_shapes: bool = False,
) -> dict[str, Any]:
    """Stream one adapter (`gen` or `disc`) tensor-by-tensor: verify parity, hash, optionally save."""
    keys = sorted(named_params.keys())
    local_sig = [
        (k, [int(s) for s in named_params[k].shape], str(named_params[k].dtype), _dtensor_meta(named_params[k]))
        for k in keys
    ]
    if dist.is_initialized() and world_size > 1:
        g_sig: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(g_sig, local_sig)
        if any(gs != g_sig[0] for gs in g_sig[1:]):
            raise RuntimeError(f"Adapter {adapter!r} parameter metadata mismatch across ranks")

    max_diff = 0.0
    has_nonfinite = False
    is_sharded_dtensor_world = (
        world_size > 1
        and all(
            sig[3][0] is True
            and sig[3][4] == tuple(range(world_size))
            and sig[3][5] is not None
            and any("Shard(" in pl for pl in sig[3][5])
            for sig in local_sig
        )
    )
    saved_cpu: dict[str, torch.Tensor] | None = {} if (rank == 0 and save_path is not None) else None
    master = hashlib.sha256()
    shapes: dict[str, list[int]] = {}
    total_params = 0
    block_sq: dict[str, float] = {}
    hash_pool = ThreadPoolExecutor(max_workers=_HASH_WORKERS) if rank == 0 else None
    pending_hashes: list[tuple[str, list[int], Any]] = []

    def _drain_one() -> None:
        nk, nshp, fut = pending_hashes.pop(0)
        dig = fut.result()
        master.update(
            nk.encode("utf-8")
            + b"\0"
            + ",".join(str(x) for x in nshp).encode("ascii")
            + b"\0"
            + dig.encode("ascii")
            + b"\n"
        )

    try:
        for k in keys:
            p = named_params[k]
            full_t = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()  # type: ignore[operator]
            tf = full_t.to(device=device, dtype=torch.float32) if full_t.dtype != torch.float32 or full_t.device != device else full_t
            if not bool(torch.isfinite(tf).all().item()):
                has_nonfinite = True
            if dist.is_initialized() and world_size > 1 and not is_sharded_dtensor_world:
                t_min = tf.clone()
                t_max = tf.clone()
                dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
                dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                d = float((t_max - t_min).abs().max().item()) if tf.numel() > 0 else 0.0
                del t_min, t_max
                if not math.isfinite(d):
                    has_nonfinite = True
                elif d > max_diff:
                    max_diff = d
            if rank == 0:
                bk = _block_key(k)
                nrm = float(torch.linalg.vector_norm(tf, dtype=torch.float64).item()) if tf.numel() > 0 else 0.0
                block_sq[bk] = block_sq.get(bk, 0.0) + nrm * nrm
                cpu_t = tf.detach().cpu().contiguous()
                shp = [int(s) for s in cpu_t.shape]
                total_params += int(cpu_t.numel())
                assert hash_pool is not None
                pending_hashes.append((k, shp, hash_pool.submit(_sha256_tensor_bytes, cpu_t)))
                if saved_cpu is None and len(pending_hashes) >= 16:
                    _drain_one()
                if want_shapes:
                    shapes[k] = shp
                if saved_cpu is not None:
                    saved_cpu[k] = cpu_t
            del tf, full_t
        while pending_hashes:
            _drain_one()
    finally:
        if hash_pool is not None:
            hash_pool.shutdown(wait=True)

    if dist.is_initialized() and world_size > 1:
        nf_t = torch.tensor([1 if has_nonfinite else 0], device=device, dtype=torch.int32)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        has_nonfinite = bool(nf_t.item() > 0)
    if has_nonfinite:
        max_diff = float("inf")

    if rank == 0 and saved_cpu is not None and save_path is not None:
        _save_state_safetensors(save_path, saved_cpu, adapter)
        saved_cpu.clear()

    out: dict[str, Any] = {
        "digest": master.hexdigest() if rank == 0 else None,
        "tensor_count": len(keys),
        "param_count": total_params if rank == 0 else 0,
        "cross_rank_max_diff": max_diff,
        "block_norms": {bk: math.sqrt(v) for bk, v in sorted(block_sq.items())} if rank == 0 else None,
    }
    if want_shapes and rank == 0:
        out["shapes"] = shapes
    return out


def _collect_adapter_optim(
    named_params: dict[str, torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    adapter: str,
    rank: int,
    world_size: int,
    device: torch.device,
    *,
    save_path: Path | None,
) -> dict[str, Any]:
    """Stream one adapter's `AdamW` moments tensor-by-tensor: verify parity, norms, hash, optionally save."""
    opt_param_ids = {id(p) for g in optimizer.param_groups for p in g.get("params", [])}
    keys = sorted(named_params.keys())
    if len(opt_param_ids) != len(keys):
        raise RuntimeError(
            f"Optimizer for {adapter!r} manages {len(opt_param_ids)} params, expected exactly {len(keys)}"
        )

    local_entries: list[tuple[str, list[int], str, Any, list[int], str, Any, float]] = []
    missing: list[str] = []
    for k in keys:
        p = named_params[k]
        if id(p) not in opt_param_ids:
            missing.append(k)
            continue
        st = optimizer.state.get(p)
        if not st or "exp_avg" not in st or "exp_avg_sq" not in st:
            missing.append(k)
            continue
        em, ev = st["exp_avg"], st["exp_avg_sq"]
        raw_step = st.get("step", 0)
        sv = float(raw_step.detach().cpu().reshape(-1)[0].item()) if isinstance(raw_step, torch.Tensor) else float(raw_step)
        local_entries.append((
            k,
            [int(s) for s in em.shape],
            str(em.dtype),
            _dtensor_meta(em),
            [int(s) for s in ev.shape],
            str(ev.dtype),
            _dtensor_meta(ev),
            sv,
        ))

    if dist.is_initialized() and world_size > 1:
        g_meta: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(g_meta, (missing, local_entries))
        if any(gm[0] for gm in g_meta):
            raise RuntimeError(f"Missing {adapter!r} optimizer state on a rank: {[gm[0][:3] for gm in g_meta]}")
        if any(gm[1] != g_meta[0][1] for gm in g_meta[1:]):
            raise RuntimeError(f"Adapter {adapter!r} optimizer metadata mismatch across ranks")
    elif missing:
        raise RuntimeError(f"Missing {adapter!r} optimizer state: {missing[:5]}")

    step_vals = {e[7] for e in local_entries}
    if len(step_vals) > 1:
        raise RuntimeError(f"Inconsistent {adapter!r} optimizer step counters: {sorted(step_vals)[:5]}")
    common_step = next(iter(step_vals)) if step_vals else None

    optim_dtypes: set[str] = set()
    max_diff = 0.0
    rel_max_diff = 0.0
    has_nonfinite = False
    v_min_global = float("inf")
    m_block_sq: dict[str, float] = {}
    v_block_sq: dict[str, float] = {}
    flat_save: dict[str, torch.Tensor] | None = {} if (rank == 0 and save_path is not None) else None
    steps_map: dict[str, float] = {}
    master = hashlib.sha256()
    hash_pool_o = ThreadPoolExecutor(max_workers=_HASH_WORKERS) if rank == 0 else None
    pending_opt: list[tuple[str, float, Any, Any]] = []

    def _drain_opt_one() -> None:
        nk, nsv, fm, fv = pending_opt.pop(0)
        dm_h, dv_h = fm.result(), fv.result()
        master.update(
            nk.encode("utf-8")
            + b"\0"
            + f"{nsv:.1f}".encode("ascii")
            + b"\0"
            + dm_h.encode("ascii")
            + b"\0"
            + dv_h.encode("ascii")
            + b"\n"
        )

    try:
        for k, _, dm, dtm_m, _, dv, dtm_v, sv in local_entries:
            optim_dtypes.add(dm)
            optim_dtypes.add(dv)
            st = optimizer.state[named_params[k]]
            em_raw, ev_raw = st["exp_avg"], st["exp_avg_sq"]
            futs: list[Any] = []
            bk = _block_key(k)
            for tag, raw_t, dtm, bmap in (("m", em_raw, dtm_m, m_block_sq), ("v", ev_raw, dtm_v, v_block_sq)):
                is_sharded = (
                    world_size > 1
                    and dtm[0] is True
                    and dtm[4] == tuple(range(world_size))
                    and dtm[5] is not None
                    and any("Shard(" in pl for pl in dtm[5])
                )
                full_t = raw_t.full_tensor() if hasattr(raw_t, "full_tensor") else raw_t.detach()  # type: ignore[operator]
                tf = full_t.to(device=device, dtype=torch.float32) if full_t.dtype != torch.float32 or full_t.device != device else full_t
                if not bool(torch.isfinite(tf).all().item()):
                    has_nonfinite = True
                if tag == "v" and tf.numel() > 0:
                    vmin = float(tf.min().item())
                    if vmin < v_min_global:
                        v_min_global = vmin
                if dist.is_initialized() and world_size > 1 and not is_sharded:
                    t_min = tf.clone()
                    t_max = tf.clone()
                    dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
                    dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                    if tf.numel() > 0:
                        abs_d = (t_max - t_min).abs()
                        d = float(abs_d.max().item())
                        denom = torch.maximum(t_max.abs(), t_min.abs()).clamp_min(1e-12)
                        rd = float((abs_d / denom).max().item())
                        del abs_d, denom
                    else:
                        d = rd = 0.0
                    del t_min, t_max
                    if not math.isfinite(d) or not math.isfinite(rd):
                        has_nonfinite = True
                    else:
                        max_diff = max(max_diff, d)
                        rel_max_diff = max(rel_max_diff, rd)
                if rank == 0:
                    nrm = float(torch.linalg.vector_norm(tf, dtype=torch.float64).item()) if tf.numel() > 0 else 0.0
                    bmap[bk] = bmap.get(bk, 0.0) + nrm * nrm
                    cpu_t = tf.detach().cpu().contiguous()
                    assert hash_pool_o is not None
                    futs.append(hash_pool_o.submit(_sha256_tensor_bytes, cpu_t))
                    if flat_save is not None:
                        flat_save[f"{k}__{tag}"] = cpu_t
                del tf, full_t
            if rank == 0:
                steps_map[k] = sv
                pending_opt.append((k, sv, futs[0], futs[1]))
                if flat_save is None and len(pending_opt) >= 8:
                    _drain_opt_one()
        while pending_opt:
            _drain_opt_one()
    finally:
        if hash_pool_o is not None:
            hash_pool_o.shutdown(wait=True)

    if dist.is_initialized() and world_size > 1:
        nf_t = torch.tensor([1 if has_nonfinite else 0], device=device, dtype=torch.int32)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        has_nonfinite = bool(nf_t.item() > 0)
        vm_t = torch.tensor([v_min_global], device=device, dtype=torch.float64)
        dist.all_reduce(vm_t, op=dist.ReduceOp.MIN)
        v_min_global = float(vm_t.item())
    if has_nonfinite:
        max_diff = float("inf")
        rel_max_diff = float("inf")

    if rank == 0 and flat_save is not None and save_path is not None:
        _save_optim_safetensors(save_path, flat_save, steps_map, adapter)
        flat_save.clear()

    return {
        "digest": master.hexdigest() if rank == 0 else None,
        "dtypes": sorted(optim_dtypes),
        "step_counter": common_step,
        "cross_rank_max_diff": max_diff,
        "cross_rank_rel_max_diff": rel_max_diff,
        "exp_avg_sq_min": v_min_global if math.isfinite(v_min_global) else None,
        "m_block_norms": {bk: math.sqrt(v) for bk, v in sorted(m_block_sq.items())} if rank == 0 else None,
        "v_block_norms": {bk: math.sqrt(v) for bk, v in sorted(v_block_sq.items())} if rank == 0 else None,
    }


def _snapshot_param_groups(optimizer: torch.optim.Optimizer) -> list[dict[str, Any]]:
    groups = []
    for g in optimizer.param_groups:
        betas = g.get("betas", (None, None))
        b0 = float(betas[0].item() if isinstance(betas[0], torch.Tensor) else betas[0])
        b1 = float(betas[1].item() if isinstance(betas[1], torch.Tensor) else betas[1])
        lr = float(g["lr"].item() if isinstance(g["lr"], torch.Tensor) else g["lr"])
        groups.append({
            "lr": lr,
            "betas": [b0, b1],
            "eps": float(g.get("eps", 0.0)),
            "weight_decay": float(g.get("weight_decay", 0.0)),
            "amsgrad": bool(g.get("amsgrad", False)),
            "maximize": bool(g.get("maximize", False)),
            "decoupled_weight_decay": bool(g.get("decoupled_weight_decay", type(optimizer).__name__ == "AdamW")),
            "num_params": len(g.get("params", [])),
            "optimizer_class": f"{type(optimizer).__module__}.{type(optimizer).__name__}",
        })
    return groups


def _move_witnesses_to_cpu(wlist: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scalar_keys = {
        "d_q",
        "d_tau",
        "g_q",
        "g_tau",
        "d_video_fake_loss",
        "d_audio_fake_loss",
        "g_video_reg_loss",
        "g_audio_reg_loss",
        "g_video_mirror_loss",
        "g_audio_mirror_loss",
        "g_video_dist_loss",
        "g_audio_dist_loss",
    }
    out: list[dict[str, Any]] = []
    for rec in wlist:
        item: dict[str, Any] = {}
        for k, v in rec.items():
            if k in scalar_keys and isinstance(v, torch.Tensor):
                item[k] = float(v.detach().cpu().item())
            elif isinstance(v, torch.Tensor):
                item[k] = v.detach().cpu().contiguous()
            else:
                item[k] = v
        out.append(item)
    return out


def _export_rollout_cpu(runner: Any) -> dict[str, dict[int, dict[str, Any]]]:
    snap: dict[str, dict[int, dict[str, Any]]] = {"fake": {}, "generator": {}}
    if runner is None or not hasattr(runner, "rollout_states"):
        return snap
    for role in ("fake", "generator"):
        for slot, entry in (runner.rollout_states.get(role) or {}).items():
            cond = entry.get("condition") or {}
            snap[role][int(slot)] = {
                "step_idx": int(entry["step_idx"]),
                "sample_idx": int(cond["sample_idx"]),
                "video_rows": entry["video_rows"].detach().contiguous().cpu().to(torch.float32),
                "audio_rows": entry["audio_rows"].detach().contiguous().cpu().to(torch.float32),
            }
    return snap


def _notify_clock(sock_path: str | None, event: str, step: int) -> None:
    if not sock_path:
        return
    msg = (json.dumps({"event": event, "step": int(step)}) + "\n").encode("ascii")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(10.0)
        s.connect(sock_path)
        s.sendall(msg)
        resp = s.recv(16)
        if not resp.startswith(b"OK"):
            raise RuntimeError(f"Controller clock rejected ({event}, step={step}): {resp!r}")


class _BenchHooks:
    def __init__(self, spec: dict[str, Any], rank: int, world_size: int, device: torch.device) -> None:
        self._spec = spec
        self._mode = str(spec["mode"])
        self._out_dir = Path(spec["out_dir"])
        self._rank = rank
        self._world_size = world_size
        self._device = device
        self._clock_sock = spec.get("step_clock_sock") if rank == 0 else None
        self._audit_steps = {int(x) for x in spec.get("audit_steps", [])}
        self._save_state_steps = {int(x) for x in spec.get("save_state_steps", [])}
        self._save_optim_steps = {int(x) for x in spec.get("save_optim_steps", [])}
        self._digest_optim_steps = {int(x) for x in spec.get("digest_optim_steps", [])}
        self._save_before_steps = {int(x) for x in spec.get("save_before_steps", [])}
        self._save_optim_before_steps = {int(x) for x in spec.get("save_optim_before_steps", [])}
        self._fixture_spec = spec.get("fixture_spec")
        self._fixture_manifest_out = Path(spec["fixture_manifest_out"]) if spec.get("fixture_manifest_out") else None
        self._profile_step = int(spec.get("profile_step", 1))
        self._profiler: Any = None
        self._step_t0: float | None = None
        self._active_step: int | None = None
        self._seen_steps: list[int] = []
        self._step_records: list[dict[str, Any]] = []
        self._step_opt_order: list[str] = []
        self._step_opt_events: dict[str, list[dict[str, Any]]] = {"disc": [], "gen": []}
        self._step_grad_dtypes: dict[str, set[str]] = {"disc": set(), "gen": set()}
        self._total_opt_events = {"disc": 0, "gen": 0}
        self._init_done = False
        self._wrapped_opt_ids: set[int] = set()
        self._summary: dict[str, Any] = {
            "mode": self._mode,
            "world_size": world_size,
            "expected_steps": int(spec["expected_steps"]),
            "library_versions": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
            },
        }
        if rank == 0:
            self._out_dir.mkdir(parents=True, exist_ok=True)

    def _sync_all(self) -> None:
        torch.cuda.synchronize(self._device)
        if dist.is_initialized() and self._world_size > 1:
            dist.barrier()

    def _wrap_optimizer(self, optimizer: torch.optim.Optimizer, role: str) -> None:
        oid = id(optimizer)
        if oid in self._wrapped_opt_ids:
            return
        if not isinstance(optimizer, torch.optim.AdamW):
            raise RuntimeError(f"Exact optimizer policy ({role}) requires torch.optim.AdamW, got {type(optimizer)}")
        orig_step = optimizer.step

        def _counted_step(*a: Any, **kw: Any) -> Any:
            for g in optimizer.param_groups:
                for p in g.get("params", []):
                    if p.grad is not None:
                        self._step_grad_dtypes[role].add(str(p.grad.dtype))
            self._step_opt_order.append(role)
            self._step_opt_events[role].append({"param_groups": _snapshot_param_groups(optimizer)})
            self._total_opt_events[role] += 1
            return orig_step(*a, **kw)

        optimizer.step = _counted_step  # type: ignore[method-assign]
        self._wrapped_opt_ids.add(oid)

    def should_audit_step(self, step: int) -> bool:
        return int(step) in self._audit_steps

    def should_use_fixture(self) -> bool:
        return self._mode == "fixture_train"

    def get_fixture_spec(self) -> dict[str, Any]:
        if not isinstance(self._fixture_spec, dict):
            raise RuntimeError("No fixture_spec configured for fixture_train")
        return dict(self._fixture_spec)

    def on_init_complete(
        self,
        *,
        args: Any = None,
        model: torch.nn.Module,
        optimizer_d: torch.optim.Optimizer,
        optimizer_g: torch.optim.Optimizer,
        runner: Any = None,
        **extra: Any,
    ) -> None:
        if self._init_done:
            raise RuntimeError("on_init_complete called more than once")
        if id(optimizer_d) == id(optimizer_g):
            raise RuntimeError("optimizer_d and optimizer_g must be distinct AdamW instances")
        self._wrap_optimizer(optimizer_d, "disc")
        self._wrap_optimizer(optimizer_g, "gen")
        self._sync_all()

        td, fd, bd, frozen_total, by_adapter, fp32_mods, tf32_mm, tf32_cudnn = _inspect_dtypes_and_frozen(model, self._world_size)
        disc_info = _collect_adapter_state(
            by_adapter["disc"], "disc", self._rank, self._world_size, self._device, save_path=None, want_shapes=True
        )
        gen_info = _collect_adapter_state(
            by_adapter["gen"], "gen", self._rank, self._world_size, self._device, save_path=None, want_shapes=True
        )
        local_pg = {
            "disc": _snapshot_param_groups(optimizer_d),
            "gen": _snapshot_param_groups(optimizer_g),
        }
        if dist.is_initialized() and self._world_size > 1:
            g_pg: list[Any] = [None for _ in range(self._world_size)]
            dist.all_gather_object(g_pg, local_pg)
            if any(pg != g_pg[0] for pg in g_pg[1:]):
                raise RuntimeError("Initial AdamW param_groups mismatch across ranks")

        if self._rank == 0:
            self._summary.update({
                "disc_init_digest": disc_info["digest"],
                "gen_init_digest": gen_info["digest"],
                "disc_init_tensor_count": disc_info["tensor_count"],
                "gen_init_tensor_count": gen_info["tensor_count"],
                "disc_init_param_count": disc_info["param_count"],
                "gen_init_param_count": gen_info["param_count"],
                "disc_init_param_shapes": disc_info["shapes"],
                "gen_init_param_shapes": gen_info["shapes"],
                "disc_init_cross_rank_max_diff": disc_info["cross_rank_max_diff"],
                "gen_init_cross_rank_max_diff": gen_info["cross_rank_max_diff"],
                "init_trainable_param_dtypes": td,
                "init_frozen_param_dtypes": fd,
                "init_large_buffer_dtypes": bd,
                "init_fp32_module_dtypes": fp32_mods,
                "init_allow_tf32_matmul": tf32_mm,
                "init_allow_tf32_cudnn": tf32_cudnn,
                "init_frozen_param_count_sum_ranks": frozen_total,
                "init_param_groups_d": local_pg["disc"],
                "init_param_groups_g": local_pg["gen"],
            })

        if self._fixture_manifest_out is not None and isinstance(self._fixture_spec, dict) and self._rank == 0:
            # Deterministic lightweight manifest (~100 KiB) pinning fixture init without writing a 10.4 GiB file.
            self._fixture_manifest_out.parent.mkdir(parents=True, exist_ok=True)
            fix_manifest = {
                "schema": "researchboost-anyflow2-h3-fixture@1",
                "base_disc_init_digest": disc_info["digest"],
                "base_gen_init_digest": gen_info["digest"],
                "fixture_init_seed": int(self._fixture_spec["fixture_init_seed"]),
                "fixture_nonzero_b_std": float(self._fixture_spec["fixture_nonzero_b_std"]),
                "disc_tensor_count": disc_info["tensor_count"],
                "gen_tensor_count": gen_info["tensor_count"],
                "disc_param_count": disc_info["param_count"],
                "gen_param_count": gen_info["param_count"],
            }
            tmp_fm = self._fixture_manifest_out.with_name(f".{self._fixture_manifest_out.name}.tmp")
            tmp_fm.write_text(json.dumps(fix_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_fm, self._fixture_manifest_out)

        self._init_done = True
        self._sync_all()
        if self._rank == 0:
            _notify_clock(self._clock_sock, "init_done", -1)

    def on_step_start(
        self,
        step: int,
        *,
        model: torch.nn.Module,
        optimizer_d: torch.optim.Optimizer,
        optimizer_g: torch.optim.Optimizer,
        runner: Any = None,
        **extra: Any,
    ) -> None:
        if not self._init_done:
            raise RuntimeError("on_step_start called before on_init_complete")
        if self._active_step is not None:
            raise RuntimeError(f"Nested on_step_start({step}) while step {self._active_step} is active")
        self._wrap_optimizer(optimizer_d, "disc")
        self._wrap_optimizer(optimizer_g, "gen")
        st = int(step)
        if self._rank == 0:
            _notify_clock(self._clock_sock, "pre_start", st)
        if st in self._save_before_steps or st in self._save_optim_before_steps:
            _, _, _, _, by_adapter, _, _, _ = _inspect_dtypes_and_frozen(model, self._world_size)
            if st in self._save_before_steps:
                _collect_adapter_state(
                    by_adapter["disc"], "disc", self._rank, self._world_size, self._device,
                    save_path=self._out_dir / f"disc_state_step{st}_before.safetensors",
                )
                _collect_adapter_state(
                    by_adapter["gen"], "gen", self._rank, self._world_size, self._device,
                    save_path=self._out_dir / f"gen_state_step{st}_before.safetensors",
                )
                rsnap = _export_rollout_cpu(runner)
                rp = self._out_dir / f"rollout_step{st}_before_rank{self._rank}.pt"
                rtmp = self._out_dir / f".rollout_step{st}_before_rank{self._rank}.pt.tmp"
                torch.save(rsnap, str(rtmp))
                os.chmod(rtmp, 0o644)
                os.replace(rtmp, rp)
            if st in self._save_optim_before_steps:
                _collect_adapter_optim(
                    by_adapter["disc"], optimizer_d, "disc", self._rank, self._world_size, self._device,
                    save_path=self._out_dir / f"disc_optim_step{st}_before.safetensors",
                )
                _collect_adapter_optim(
                    by_adapter["gen"], optimizer_g, "gen", self._rank, self._world_size, self._device,
                    save_path=self._out_dir / f"gen_optim_step{st}_before.safetensors",
                )

        self._step_opt_order = []
        self._step_opt_events = {"disc": [], "gen": []}
        self._step_grad_dtypes = {"disc": set(), "gen": set()}
        torch.cuda.reset_peak_memory_stats(self._device)
        self._sync_all()
        if self._mode == "profile" and st == self._profile_step:
            acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            self._profiler = torch.profiler.profile(activities=acts, record_shapes=True, with_stack=False)
            self._profiler.__enter__()
        if self._rank == 0:
            _notify_clock(self._clock_sock, "start", st)
        if dist.is_initialized() and self._world_size > 1:
            dist.barrier()
        self._step_t0 = time.monotonic()
        self._active_step = st

    def on_step_end(
        self,
        step: int,
        *,
        model: torch.nn.Module,
        optimizer_d: torch.optim.Optimizer,
        optimizer_g: torch.optim.Optimizer,
        runner: Any = None,
        packed_metrics: torch.Tensor,
        d_grad_norm: torch.Tensor | float,
        g_grad_norm: torch.Tensor | float,
        witnesses: list[dict[str, Any]] | None = None,
        **extra: Any,
    ) -> None:
        st = int(step)
        if self._active_step != st or self._step_t0 is None:
            raise RuntimeError(f"Mismatched on_step_end({st}) for active_step={self._active_step}")
        torch.cuda.synchronize(self._device)
        local_dur = max(0.0, time.monotonic() - self._step_t0)
        if dist.is_initialized() and self._world_size > 1:
            dist.barrier()
        if self._rank == 0:
            _notify_clock(self._clock_sock, "end", st)
        total_dur = max(0.0, time.monotonic() - self._step_t0)
        self._active_step = None
        self._step_t0 = None

        if self._profiler is not None:
            self._profiler.__exit__(None, None, None)
            trace_dir = self._out_dir / "trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            self._profiler.export_chrome_trace(str(trace_dir / f"trace_rank{self._rank}.json"))
            self._profiler = None

        # Copy deferred GPU scalar metrics & grad norms strictly after clock stop ack.
        mv = [float(x) for x in packed_metrics.detach().cpu().reshape(-1).tolist()]
        if len(mv) != 8:
            raise RuntimeError(f"Expected 8 packed step metrics, got {len(mv)}")
        d_gn = float(d_grad_norm.detach().cpu().item()) if isinstance(d_grad_norm, torch.Tensor) else float(d_grad_norm)
        g_gn = float(g_grad_norm.detach().cpu().item()) if isinstance(g_grad_norm, torch.Tensor) else float(g_grad_norm)

        peak_alloc_mib = float(torch.cuda.max_memory_allocated(self._device)) / (1024.0 * 1024.0)
        peak_res_mib = float(torch.cuda.max_memory_reserved(self._device)) / (1024.0 * 1024.0)
        if dist.is_initialized() and self._world_size > 1:
            g_stats: list[Any] = [None for _ in range(self._world_size)]
            dist.all_gather_object(g_stats, (local_dur, peak_alloc_mib, peak_res_mib))
        else:
            g_stats = [(local_dur, peak_alloc_mib, peak_res_mib)]

        gd_d = sorted(self._step_grad_dtypes["disc"])
        gd_g = sorted(self._step_grad_dtypes["gen"])
        if dist.is_initialized() and self._world_size > 1:
            g_opt: list[Any] = [None for _ in range(self._world_size)]
            dist.all_gather_object(g_opt, (self._step_opt_order, self._step_opt_events, gd_d, gd_g))
            if any(go[0] != g_opt[0][0] or go[1] != g_opt[0][1] for go in g_opt[1:]):
                raise RuntimeError(f"step {st}: AdamW opt_events/order mismatch across ranks")
            merged_d: set[str] = set()
            merged_g: set[str] = set()
            for _, _, rd, rg in g_opt:
                merged_d.update(rd)
                merged_g.update(rg)
            gd_d = sorted(merged_d)
            gd_g = sorted(merged_g)

        need_state = (st in self._audit_steps) or (st in self._save_state_steps)
        save_state = st in self._save_state_steps
        save_opt = st in self._save_optim_steps
        need_opt = save_opt or (st in self._digest_optim_steps) or (st in self._audit_steps)

        td = fd = bd = fp32_mods = None
        tf32_mm = tf32_cudnn = None
        frozen_total = 0
        disc_st = gen_st = disc_opt = gen_opt = None
        if need_state or need_opt:
            td, fd, bd, frozen_total, by_adapter, fp32_mods, tf32_mm, tf32_cudnn = _inspect_dtypes_and_frozen(model, self._world_size)
            if need_state:
                disc_st = _collect_adapter_state(
                    by_adapter["disc"], "disc", self._rank, self._world_size, self._device,
                    save_path=(self._out_dir / f"disc_state_step{st}_after.safetensors") if save_state else None,
                )
                gen_st = _collect_adapter_state(
                    by_adapter["gen"], "gen", self._rank, self._world_size, self._device,
                    save_path=(self._out_dir / f"gen_state_step{st}_after.safetensors") if save_state else None,
                )
            if need_opt:
                disc_opt = _collect_adapter_optim(
                    by_adapter["disc"], optimizer_d, "disc", self._rank, self._world_size, self._device,
                    save_path=(self._out_dir / f"disc_optim_step{st}_after.safetensors") if save_opt else None,
                )
                gen_opt = _collect_adapter_optim(
                    by_adapter["gen"], optimizer_g, "gen", self._rank, self._world_size, self._device,
                    save_path=(self._out_dir / f"gen_optim_step{st}_after.safetensors") if save_opt else None,
                )

        if st in self._audit_steps:
            wlist = _move_witnesses_to_cpu(list(witnesses or []))
            wpath = self._out_dir / f"witness_step{st}_rank{self._rank}.pt"
            wtmp = self._out_dir / f".witness_step{st}_rank{self._rank}.pt.tmp"
            torch.save(wlist, str(wtmp))
            os.chmod(wtmp, 0o644)
            os.replace(wtmp, wpath)

        self._seen_steps.append(st)
        if self._rank == 0:
            self._step_records.append({
                "step": st,
                "duration_sec": total_dur,
                "rank_durations_sec": [float(x[0]) for x in g_stats],
                "peak_allocated_mib": [float(x[1]) for x in g_stats],
                "peak_reserved_mib": [float(x[2]) for x in g_stats],
                "d_video_fake_loss": mv[0],
                "d_audio_fake_loss": mv[1],
                "d_total_loss": mv[2],
                "g_video_reg_loss": mv[3],
                "g_audio_reg_loss": mv[4],
                "g_video_dist_loss": mv[5],
                "g_audio_dist_loss": mv[6],
                "g_total_loss": mv[7],
                "loss": mv[2] + mv[7],
                "d_grad_norm": d_gn,
                "g_grad_norm": g_gn,
                "opt_step_order": list(self._step_opt_order),
                "opt_events_d": list(self._step_opt_events["disc"]),
                "opt_events_g": list(self._step_opt_events["gen"]),
                "disc_state": disc_st,
                "gen_state": gen_st,
                "disc_optim": disc_opt,
                "gen_optim": gen_opt,
                "trainable_param_dtypes": td,
                "frozen_param_dtypes": fd,
                "grad_dtypes_d": gd_d,
                "grad_dtypes_g": gd_g,
                "large_buffer_dtypes": bd,
                "fp32_module_dtypes": fp32_mods,
                "allow_tf32_matmul": tf32_mm,
                "allow_tf32_cudnn": tf32_cudnn,
                "frozen_param_count_sum_ranks": frozen_total,
            })
        self._sync_all()
        if self._rank == 0:
            _notify_clock(self._clock_sock, "hook_done", st)

    def on_run_complete(self, **extra: Any) -> None:
        self._sync_all()
        if self._rank == 0:
            self._summary["seen_steps"] = list(self._seen_steps)
            self._summary["total_opt_events"] = dict(self._total_opt_events)
            self._summary["steps"] = list(self._step_records)
            out_p = self._out_dir / "run_summary.json"
            tmp_p = self._out_dir / ".run_summary.json.tmp"
            tmp_p.write_text(json.dumps(self._summary, indent=2) + "\n", encoding="utf-8")
            os.chmod(tmp_p, 0o644)
            os.replace(tmp_p, out_p)
        self._sync_all()


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    torch.set_num_threads(4)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-spec", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.bench_spec.read_text(encoding="utf-8"))

    anyflow_root = str((Path(spec["tree"]).resolve() / "AnyFlow2.0"))
    if anyflow_root not in sys.path:
        sys.path.insert(0, anyflow_root)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device, timeout=datetime.timedelta(seconds=600))

    try:
        mod = importlib.import_module("anyflow.trainers.train_h3_t2va_shared")
        parser = mod.build_arg_parser()
        train_args = parser.parse_args(list(spec["cli_args"]))
        hooks = _BenchHooks(spec, rank=rank, world_size=world_size, device=device)
        mod.main(train_args, bench_hooks=hooks)
        return 0
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
