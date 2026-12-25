"""Trusted torchrun launcher shim invoked by `bench.py` for `researchboost/lingbot_video_moe`.

Runs under user `agent` during candidate evaluation while sending monotonic
step start/end notifications over the root-owned controller `AF_UNIX` socket
(`SO_PEERCRED`), auditing strict BF16/FP32 parameter/buffer/optimizer-state
dtypes (compatible with DDP, FSDP2, EP=2 expert sharding, and fused w13/QKV
frozen weights), saving compact flat `safetensors` snapshots for the 672 FP32
trainable LoRA tensors (`~145.5 MiB`) and `AdamW` moments (`~291.0 MiB`), and
writing per-rank MoE router/output/prediction witnesses.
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
import socket
import sys
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.distributed as dist

_HASH_WORKERS = 8
_DISALLOWED_RAW_DTYPES = {
    "torch.float8_e4m3fn",
    "torch.float8_e4m3fnuz",
    "torch.float8_e5m2",
    "torch.float8_e5m2fnuz",
    "torch.float16",
    "torch.int8",
    "torch.uint8",  # checked separately on parameters only; small lookup buffers <= 64 KiB allowed
}
_LARGE_BUFFER_MIN_BYTES = 65536


def _hash_one_tensor(item: tuple[str, torch.Tensor]) -> tuple[str, str, list[int]]:
    name, t = item
    # Keep converted contiguous CPU float32 tensor alive across hashing.
    tc = t.detach().contiguous().cpu().to(torch.float32)
    h = hashlib.sha256()
    if tc.numel() > 0:
        h.update(memoryview(tc.view(torch.uint8).numpy()))
    return name, h.hexdigest(), [int(s) for s in tc.shape]


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> tuple[str, dict[str, list[int]]]:
    items = [(k, sd[k]) for k in sorted(sd.keys())]
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as ex:
        results = list(ex.map(_hash_one_tensor, items))
    master = hashlib.sha256()
    shapes: dict[str, list[int]] = {}
    for name, thash, shp in results:
        master.update(name.encode("utf-8") + b"\0" + ",".join(str(x) for x in shp).encode("ascii") + b"\0" + thash.encode("ascii") + b"\n")
        shapes[name] = shp
    return master.hexdigest(), shapes


def _optim_dict_sha256(opt_sd: dict[str, dict[str, Any]]) -> str:
    flat_items: list[tuple[str, torch.Tensor]] = []
    keys_sorted = sorted(opt_sd.keys())
    for k in keys_sorted:
        flat_items.append((f"{k}::m", opt_sd[k]["exp_avg"]))
        flat_items.append((f"{k}::v", opt_sd[k]["exp_avg_sq"]))
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as ex:
        hashed = dict((name, thash) for name, thash, _ in ex.map(_hash_one_tensor, flat_items))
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


def _save_state_safetensors(path: Path, sd: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    out = {k: sd[k].detach().contiguous().cpu().to(torch.float32) for k in sorted(sd.keys())}
    save_file(out, str(tmp), metadata={"format": "lingbot_moe_state_f32@1"})
    os.replace(tmp, path)


def _save_optim_safetensors(path: Path, opt_sd: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    flat: dict[str, torch.Tensor] = {}
    steps_map: dict[str, float] = {}
    for k in sorted(opt_sd.keys()):
        flat[f"{k}__m"] = opt_sd[k]["exp_avg"].detach().contiguous().cpu().to(torch.float32)
        flat[f"{k}__v"] = opt_sd[k]["exp_avg_sq"].detach().contiguous().cpu().to(torch.float32)
        steps_map[k] = float(opt_sd[k]["step"])
    save_file(flat, str(tmp), metadata={"format": "lingbot_moe_optim_f32@1", "steps_json": json.dumps(steps_map, sort_keys=True)})
    os.replace(tmp, path)


def _strip_wrapper_prefix(name: str) -> str:
    for pfx in ("_orig_mod.", "module."):
        while name.startswith(pfx):
            name = name[len(pfx) :]
    return name


def _dtensor_meta(t: torch.Tensor) -> tuple[bool, Any, Any, Any, Any, Any]:
    is_dt = hasattr(t, "full_tensor")
    if not is_dt:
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


def _raw_full_tensor_cpu(t: torch.Tensor) -> tuple[str, torch.Tensor]:
    raw_dtype = str(t.dtype)
    if hasattr(t, "full_tensor"):
        t = t.full_tensor()  # type: ignore[operator]
    return raw_dtype, t.detach().cpu().contiguous()


def _inspect_and_collect_model(
    model: torch.nn.Module,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor] | None, list[str], list[str], list[str], float, int]:
    """Inspect ALL parameters & large buffers for A1 dtype compliance; gather trainable LoRA state on rank 0."""
    trainable_dtypes: set[str] = set()
    frozen_dtypes: set[str] = set()
    buf_dtypes: set[str] = set()
    named_trainable_raw: dict[str, torch.nn.Parameter] = {}
    frozen_param_count_local = 0

    for raw_name, p in model.named_parameters():
        name = _strip_wrapper_prefix(raw_name)
        rd = str(p.dtype)
        if p.requires_grad:
            trainable_dtypes.add(rd)
            if name in named_trainable_raw:
                raise RuntimeError(f"Duplicate normalized trainable parameter name: {name}")
            named_trainable_raw[name] = p
        else:
            frozen_dtypes.add(rd)
            frozen_param_count_local += int(p.numel())

    for _raw_name, b in model.named_buffers():
        bd_str = str(b.dtype)
        nbytes = int(b.numel()) * int(b.element_size())
        # Record all non-uint8 buffers regardless of size; allow tiny uint8 lookup tables (< 64 KiB).
        if bd_str != "torch.uint8" or nbytes >= _LARGE_BUFFER_MIN_BYTES:
            buf_dtypes.add(bd_str)

    # Exchange canonical trainable metadata (name, global shape, dtype, DTensor flag) across all ranks
    # BEFORE entering any full_tensor() or all_reduce() collective so mismatches fail cleanly instead of hanging.
    local_keys = sorted(named_trainable_raw.keys())
    local_sig = [
        (k, [int(s) for s in named_trainable_raw[k].shape], str(named_trainable_raw[k].dtype), _dtensor_meta(named_trainable_raw[k]))
        for k in local_keys
    ]
    if dist.is_initialized() and world_size > 1:
        gathered_sig: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_sig, local_sig)
        if any(gs != gathered_sig[0] for gs in gathered_sig[1:]):
            raise RuntimeError("Trainable parameter metadata (keys/shapes/dtypes/DTensor) mismatch across ranks")

    local_trainable: dict[str, torch.Tensor] = {}
    for k in local_keys:
        _, full_cpu = _raw_full_tensor_cpu(named_trainable_raw[k])
        local_trainable[k] = full_cpu

    # Cross-rank dtype union so a violation on any rank is always surfaced.
    if dist.is_initialized() and world_size > 1:
        gathered_meta: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(
            gathered_meta,
            (sorted(trainable_dtypes), sorted(frozen_dtypes), sorted(buf_dtypes), frozen_param_count_local),
        )
        for td, fd, bd, _ in gathered_meta:
            trainable_dtypes.update(td)
            frozen_dtypes.update(fd)
            buf_dtypes.update(bd)
        frozen_total = sum(int(x[3]) for x in gathered_meta)
    else:
        frozen_total = frozen_param_count_local

    # Cross-rank trainable consistency check + non-finite guard.
    max_diff = 0.0
    has_nonfinite = False
    for k in local_keys:
        tf = local_trainable[k].to(device=device, dtype=torch.float32)
        if not bool(torch.isfinite(tf).all().item()):
            has_nonfinite = True
        if dist.is_initialized() and world_size > 1:
            t_min = tf.clone()
            t_max = tf.clone()
            dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            d = float((t_max - t_min).abs().max().item()) if tf.numel() > 0 else 0.0
            if not math.isfinite(d):
                has_nonfinite = True
            elif d > max_diff:
                max_diff = d

    if dist.is_initialized() and world_size > 1:
        nf_t = torch.tensor([1 if has_nonfinite else 0], device=device, dtype=torch.int32)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        has_nonfinite = bool(nf_t.item() > 0)
    if has_nonfinite:
        max_diff = float("inf")

    return (
        local_trainable if rank == 0 else None,
        sorted(trainable_dtypes),
        sorted(frozen_dtypes),
        sorted(buf_dtypes),
        max_diff,
        frozen_total,
    )


def _collect_optim_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]] | None, list[str], float, float, float | None]:
    name_to_param: dict[str, torch.nn.Parameter] = {}
    for raw_name, p in model.named_parameters():
        if p.requires_grad:
            name_to_param[_strip_wrapper_prefix(raw_name)] = p
    opt_param_ids = {id(p) for g in optimizer.param_groups for p in g.get("params", [])}
    sorted_names = sorted(name_to_param.keys())

    local_entries: list[tuple[str, list[int], str, Any, list[int], str, Any, float]] = []
    missing_names: list[str] = []
    for name in sorted_names:
        p = name_to_param[name]
        if id(p) not in opt_param_ids:
            missing_names.append(name)
            continue
        st = optimizer.state.get(p)
        if not st or "exp_avg" not in st or "exp_avg_sq" not in st:
            missing_names.append(name)
            continue
        em, ev = st["exp_avg"], st["exp_avg_sq"]
        raw_step = st.get("step", 0)
        step_val = float(raw_step.detach().cpu().reshape(-1)[0].item()) if isinstance(raw_step, torch.Tensor) else float(raw_step)
        local_entries.append((
            name,
            [int(s) for s in em.shape],
            str(em.dtype),
            _dtensor_meta(em),
            [int(s) for s in ev.shape],
            str(ev.dtype),
            _dtensor_meta(ev),
            step_val,
        ))

    # Exchange optimizer state presence & canonical signatures across all ranks BEFORE any collective.
    if dist.is_initialized() and world_size > 1:
        g_meta: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(g_meta, (missing_names, local_entries))
        if any(gm[0] for gm in g_meta):
            raise RuntimeError(f"Missing optimizer state on at least one rank: {[gm[0][:3] for gm in g_meta]}")
        if any(gm[1] != g_meta[0][1] for gm in g_meta[1:]):
            raise RuntimeError("Optimizer state metadata (keys/shapes/dtypes/steps/DTensor) mismatch across ranks")
    elif missing_names:
        raise RuntimeError(f"Missing optimizer state for trainable parameters: {missing_names[:5]}")

    optim_dtypes: set[str] = set()
    out: dict[str, dict[str, Any]] = {}
    max_diff = 0.0
    rel_max_diff = 0.0
    has_nonfinite = False
    step_vals = {entry[7] for entry in local_entries}
    if len(step_vals) > 1:
        raise RuntimeError(f"Inconsistent optimizer step counters across trainable tensors: {sorted(step_vals)[:5]}")
    common_step = next(iter(step_vals)) if step_vals else None
    for name, _, _, _, _, _, _, step_val in local_entries:
        st = optimizer.state[name_to_param[name]]
        dm, fm = _raw_full_tensor_cpu(st["exp_avg"])
        dv, fv = _raw_full_tensor_cpu(st["exp_avg_sq"])
        optim_dtypes.add(dm)
        optim_dtypes.add(dv)
        fm_f = fm.to(torch.float32)
        fv_f = fv.to(torch.float32)
        for tf_cpu in (fm_f, fv_f):
            tf = tf_cpu.to(device=device)
            if not bool(torch.isfinite(tf).all().item()):
                has_nonfinite = True
            if dist.is_initialized() and world_size > 1:
                t_min = tf.clone()
                t_max = tf.clone()
                dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
                dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                if tf.numel() > 0:
                    abs_d = (t_max - t_min).abs()
                    d = float(abs_d.max().item())
                    denom = torch.maximum(t_max.abs(), t_min.abs()).clamp_min(1e-12)
                    rd = float((abs_d / denom).max().item())
                else:
                    d, rd = 0.0, 0.0
                if not math.isfinite(d) or not math.isfinite(rd):
                    has_nonfinite = True
                else:
                    max_diff = max(max_diff, d)
                    rel_max_diff = max(rel_max_diff, rd)
        if rank == 0:
            out[name] = {"step": step_val, "exp_avg": fm_f, "exp_avg_sq": fv_f}

    if dist.is_initialized() and world_size > 1:
        nf_t = torch.tensor([1 if has_nonfinite else 0], device=device, dtype=torch.int32)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        has_nonfinite = bool(nf_t.item() > 0)
    if has_nonfinite:
        max_diff = float("inf")
        rel_max_diff = float("inf")

    return (out if rank == 0 else None), sorted(optim_dtypes), max_diff, rel_max_diff, common_step


def _move_witnesses_to_cpu(wlist: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy deferred GPU witness tensors to CPU strictly after the step clock has stopped."""
    out: list[dict[str, Any]] = []
    for rec in wlist:
        item: dict[str, Any] = {}
        for k, v in rec.items():
            if k == "sample_loss" and isinstance(v, torch.Tensor):
                item[k] = float(v.detach().cpu().item())
            elif isinstance(v, torch.Tensor):
                item[k] = v.detach().cpu()
            elif isinstance(v, dict):
                item[k] = {
                    int(lk) if isinstance(lk, int) else lk: (lv.detach().cpu() if isinstance(lv, torch.Tensor) else lv)
                    for lk, lv in v.items()
                }
            else:
                item[k] = v
        out.append(item)
    return out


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


def _notify_clock(sock_path: str | None, event: str, step: int) -> None:
    if not sock_path:
        return
    msg = (json.dumps({"event": event, "step": int(step)}) + "\n").encode("ascii")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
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
        self._audit_steps = set(int(x) for x in spec.get("audit_steps", []))
        self._save_state_steps = set(int(x) for x in spec.get("save_state_steps", []))
        self._save_optim_steps = set(int(x) for x in spec.get("save_optim_steps", []))
        self._digest_optim_steps = set(int(x) for x in spec.get("digest_optim_steps", []))
        self._save_before_steps = set(int(x) for x in spec.get("save_before_steps", []))
        self._save_optim_before_steps = set(int(x) for x in spec.get("save_optim_before_steps", []))
        self._fixture_dir = Path(spec["fixture_dir"]) if spec.get("fixture_dir") else None
        self._profile_step = int(spec.get("profile_step", 1))
        self._profiler: Any = None
        self._step_t0: float | None = None
        self._active_step: int | None = None
        self._seen_steps: list[int] = []
        self._step_records: list[dict[str, Any]] = []
        self._step_opt_events: list[dict[str, Any]] = []
        self._step_grad_dtypes: set[str] = set()
        self._total_opt_events = 0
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

    def _wrap_optimizer(self, optimizer: torch.optim.Optimizer) -> None:
        oid = id(optimizer)
        if oid in self._wrapped_opt_ids:
            return
        if not isinstance(optimizer, torch.optim.AdamW):
            raise RuntimeError(f"Exact optimizer policy requires torch.optim.AdamW, got {type(optimizer)}")
        orig_step = optimizer.step

        def _counted_step(*a: Any, **kw: Any) -> Any:
            for g in optimizer.param_groups:
                for p in g.get("params", []):
                    if p.grad is not None:
                        self._step_grad_dtypes.add(str(p.grad.dtype))
            self._step_opt_events.append({"param_groups": _snapshot_param_groups(optimizer)})
            self._total_opt_events += 1
            return orig_step(*a, **kw)

        optimizer.step = _counted_step  # type: ignore[method-assign]
        self._wrapped_opt_ids.add(oid)

    def should_audit_step(self, step: int) -> bool:
        return int(step) in self._audit_steps

    def should_use_fixture(self) -> bool:
        return self._mode == "fixture_train"

    def load_fixture_init_lora(self) -> dict[str, torch.Tensor]:
        if self._fixture_dir is None:
            raise RuntimeError("No fixture_dir configured for fixture_train")
        p = self._fixture_dir / "init_lora.safetensors"
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(p), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                out[k] = fh.get_tensor(k).to(torch.float32)
        return out

    def on_init_complete(self, *, args: Any = None, model: torch.nn.Module, optimizer: torch.optim.Optimizer, **extra: Any) -> None:
        if self._init_done:
            raise RuntimeError("on_init_complete called more than once")
        self._wrap_optimizer(optimizer)
        self._sync_all()
        sd, td, fd, bd, max_diff, frozen_total = _inspect_and_collect_model(model, self._rank, self._world_size, self._device)
        local_init_pg = _snapshot_param_groups(optimizer)
        if dist.is_initialized() and self._world_size > 1:
            g_pg: list[Any] = [None for _ in range(self._world_size)]
            dist.all_gather_object(g_pg, local_init_pg)
            if any(pg != g_pg[0] for pg in g_pg[1:]):
                raise RuntimeError("Initial AdamW param_groups mismatch across distributed ranks")
        if self._rank == 0:
            assert sd is not None
            init_digest, shapes = _state_dict_sha256(sd)
            self._summary.update({
                "init_digest": init_digest,
                "init_param_count": sum(int(t.numel()) for t in sd.values()),
                "init_tensor_count": len(sd),
                "init_param_shapes": shapes,
                "init_cross_rank_max_diff": max_diff,
                "init_trainable_param_dtypes": td,
                "init_frozen_param_dtypes": fd,
                "init_large_buffer_dtypes": bd,
                "init_frozen_param_count_sum_ranks": frozen_total,
                "init_param_groups": local_init_pg,
            })
        self._init_done = True
        self._sync_all()

    def on_step_start(self, step: int, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer, **extra: Any) -> None:
        if not self._init_done:
            raise RuntimeError("on_step_start called before on_init_complete")
        if self._active_step is not None:
            raise RuntimeError(f"Nested on_step_start({step}) while step {self._active_step} is active")
        self._wrap_optimizer(optimizer)
        st = int(step)
        if st in self._save_before_steps:
            sd, _, _, _, _, _ = _inspect_and_collect_model(model, self._rank, self._world_size, self._device)
            if self._rank == 0 and sd is not None:
                _save_state_safetensors(self._out_dir / f"state_step{st}_before.safetensors", sd)
        if st in self._save_optim_before_steps:
            osd, _, _, _, _ = _collect_optim_state(model, optimizer, self._rank, self._world_size, self._device)
            if self._rank == 0 and osd is not None:
                _save_optim_safetensors(self._out_dir / f"optim_step{st}_before.safetensors", osd)

        self._step_opt_events = []
        self._step_grad_dtypes = set()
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
        optimizer: torch.optim.Optimizer,
        loss: float,
        grad_norm: float,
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

        peak_alloc_mib = float(torch.cuda.max_memory_allocated(self._device)) / (1024.0 * 1024.0)
        peak_res_mib = float(torch.cuda.max_memory_reserved(self._device)) / (1024.0 * 1024.0)
        if dist.is_initialized() and self._world_size > 1:
            g_stats: list[Any] = [None for _ in range(self._world_size)]
            dist.all_gather_object(g_stats, (local_dur, peak_alloc_mib, peak_res_mib))
        else:
            g_stats = [(local_dur, peak_alloc_mib, peak_res_mib)]

        need_state = (st in self._audit_steps) or (st in self._save_state_steps)
        need_opt_save = st in self._save_optim_steps
        need_opt_dig = need_opt_save or (st in self._digest_optim_steps) or (st in self._audit_steps)

        state_digest: str | None = None
        optim_digest: str | None = None
        cross_rank_max_diff = 0.0
        cross_rank_optim_max_diff = 0.0
        cross_rank_optim_rel_max_diff = 0.0
        optim_step_counter: float | None = None
        td: list[str] | None = None
        fd: list[str] | None = None
        bd: list[str] | None = None
        od: list[str] | None = None
        gd: list[str] = sorted(self._step_grad_dtypes)
        frozen_total = 0

        if dist.is_initialized() and self._world_size > 1:
            g_opt: list[Any] = [None for _ in range(self._world_size)]
            dist.all_gather_object(g_opt, (self._step_opt_events, gd))
            if any(go[0] != g_opt[0][0] for go in g_opt[1:]):
                raise RuntimeError(f"step {st}: AdamW opt_events/param_groups mismatch across ranks")
            merged_gd: set[str] = set()
            for _, rgd in g_opt:
                merged_gd.update(rgd)
            gd = sorted(merged_gd)

        if need_state:
            sd, td, fd, bd, cross_rank_max_diff, frozen_total = _inspect_and_collect_model(
                model, self._rank, self._world_size, self._device
            )
            if self._rank == 0 and sd is not None:
                state_digest, _ = _state_dict_sha256(sd)
                if st in self._save_state_steps:
                    _save_state_safetensors(self._out_dir / f"state_step{st}_after.safetensors", sd)
        if need_opt_dig:
            osd, od, cross_rank_optim_max_diff, cross_rank_optim_rel_max_diff, optim_step_counter = _collect_optim_state(
                model, optimizer, self._rank, self._world_size, self._device
            )
            if self._rank == 0 and osd is not None:
                optim_digest = _optim_dict_sha256(osd)
                if need_opt_save:
                    _save_optim_safetensors(self._out_dir / f"optim_step{st}_after.safetensors", osd)

        if st in self._audit_steps:
            wlist = _move_witnesses_to_cpu(list(witnesses or []))
            wpath = self._out_dir / f"witness_step{st}_rank{self._rank}.pt"
            wtmp = self._out_dir / f".witness_step{st}_rank{self._rank}.pt.tmp"
            torch.save(wlist, str(wtmp))
            os.replace(wtmp, wpath)

        self._seen_steps.append(st)
        if self._rank == 0:
            self._step_records.append({
                "step": st,
                "duration_sec": total_dur,
                "rank_durations_sec": [float(x[0]) for x in g_stats],
                "peak_allocated_mib": [float(x[1]) for x in g_stats],
                "peak_reserved_mib": [float(x[2]) for x in g_stats],
                "loss": float(loss),
                "grad_norm": float(grad_norm),
                "opt_step_count": len(self._step_opt_events),
                "opt_events": list(self._step_opt_events),
                "state_digest": state_digest,
                "optim_digest": optim_digest,
                "cross_rank_param_max_diff": cross_rank_max_diff,
                "cross_rank_optim_max_diff": cross_rank_optim_max_diff,
                "cross_rank_optim_rel_max_diff": cross_rank_optim_rel_max_diff,
                "optim_step_counter": optim_step_counter,
                "trainable_param_dtypes": td,
                "frozen_param_dtypes": fd,
                "grad_dtypes": gd,
                "large_buffer_dtypes": bd,
                "optim_moment_dtypes": od,
                "frozen_param_count_sum_ranks": frozen_total,
            })
        self._sync_all()

    def on_run_complete(self, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer, **extra: Any) -> None:
        self._sync_all()
        if self._rank == 0:
            self._summary["seen_steps"] = list(self._seen_steps)
            self._summary["total_opt_events"] = int(self._total_opt_events)
            self._summary["steps"] = list(self._step_records)
            out_p = self._out_dir / "run_summary.json"
            tmp_p = self._out_dir / ".run_summary.json.tmp"
            tmp_p.write_text(json.dumps(self._summary, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_p, out_p)
        self._sync_all()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-spec", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.bench_spec.read_text(encoding="utf-8"))

    tree = str(Path(spec["tree"]).resolve())
    if tree not in sys.path:
        sys.path.insert(0, tree)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device, timeout=datetime.timedelta(seconds=300))

    try:
        mod = importlib.import_module("examples.lingbot_video.model_training.special.moe_lora.train_lingbot_moe_lora")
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
