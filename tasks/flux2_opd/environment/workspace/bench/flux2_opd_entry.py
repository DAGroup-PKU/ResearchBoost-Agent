"""Frozen torchrun entry wrapper for flux2_opd runs.

Executed by ``bench.py`` under either ``/opt/flux2-env/bin/python`` (reference)
or ``/opt/candidate-env/bin/python`` (candidate). Reads judge directives from a
private config file passed via ``--bench-spec``, strips all ``FLUX2_OPD_BENCH_*``
variables from ``os.environ`` before importing the target tree, attaches global
PyTorch optimizer step post-hooks, checks raw parameter / optimizer moment /
large-buffer dtypes (strict bf16 compute + fp32 master/AdamW policy), records
SHA-256 digests of full logical fp32 weights and AdamW states, and owns every
wall-clock timestamp and out-of-clock witness dump.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

import torch
import torch.distributed as dist
import torch.optim.optimizer as _torch_optim_mod
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn.parallel import DistributedDataParallel as DDP

WRAPPER_TOKENS = (
    "_fsdp_wrapped_module.",
    "_checkpoint_wrapped_module.",
    "_orig_mod.",
    "module.",
)


def normalize_param_name(name: str) -> str:
    out = name
    changed = True
    while changed:
        changed = False
        for tok in WRAPPER_TOKENS:
            if out.startswith(tok):
                out = out[len(tok) :]
                changed = True
            if f".{tok}" in out:
                out = out.replace(f".{tok}", ".")
                changed = True
    return out


def unwrap_for_state_dict(model: torch.nn.Module) -> torch.nn.Module:
    m = model
    while not isinstance(m, FSDP) and (hasattr(m, "_orig_mod") or isinstance(m, DDP)):
        if isinstance(m, DDP):
            m = m.module
        elif hasattr(m, "_orig_mod"):
            m = m._orig_mod
    return m


def _to_cpu_fp32(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.detach()
    if hasattr(t, "full_tensor"):
        t = t.full_tensor()
    return t.to(device="cpu", dtype=torch.float32).contiguous()


def collect_module_dtypes(model: torch.nn.Module | None) -> tuple[list[str], list[str]]:
    """Return sorted distinct raw parameter dtypes and large-buffer (>=1024 elems) dtypes."""
    if model is None:
        return [], []
    p_dtypes: set[str] = set()
    b_dtypes: set[str] = set()
    for p in model.parameters():
        if p.numel() > 0:
            p_dtypes.add(str(p.dtype))
    for b in model.buffers():
        if b.numel() >= 1024:
            b_dtypes.add(str(b.dtype))
    return sorted(p_dtypes), sorted(b_dtypes)


def collect_optim_dtypes(optimizer: torch.optim.Optimizer) -> list[str]:
    dtypes: set[str] = set()
    for entry in optimizer.state.values():
        if not isinstance(entry, dict):
            continue
        for sk in ("exp_avg", "exp_avg_sq"):
            v = entry.get(sk)
            if isinstance(v, torch.Tensor) and v.numel() > 0:
                dtypes.add(str(v.dtype))
    return sorted(dtypes)


def _gather_sorted_strings(local_vals: list[str], world_size: int) -> list[str]:
    if world_size <= 1 or not dist.is_initialized():
        return sorted(set(local_vals))
    gathered: list = [None] * world_size
    dist.all_gather_object(gathered, local_vals)
    merged: set[str] = set()
    for row in gathered:
        merged.update(row or ())
    return sorted(merged)


def extract_full_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Extract normalized full logical fp32 CPU state_dict on ALL ranks."""
    m = unwrap_for_state_dict(model)
    if isinstance(m, FSDP):
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(m, StateDictType.FULL_STATE_DICT, cfg):
            raw = m.state_dict()
    else:
        raw = m.state_dict()

    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = normalize_param_name(k)
        if nk in out:
            raise RuntimeError(f"Duplicate normalized parameter key: {nk} (from {k})")
        out[nk] = _to_cpu_fp32(v)
    return out


def extract_full_optim_state(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, rank: int
) -> dict[str, dict[str, Any]]:
    """Extract normalized full logical fp32 CPU AdamW moments on rank 0 (empty dict on other ranks when sharded)."""
    m = unwrap_for_state_dict(model)
    norm_state: dict[str, dict[str, Any]] = {}
    if isinstance(m, FSDP) or any(hasattr(p, "full_tensor") for p in m.parameters()):
        try:
            osd = get_optimizer_state_dict(
                m,
                optimizer,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            raw_state = osd.get("state", {})
            if rank == 0 and raw_state and all(isinstance(k, str) for k in raw_state.keys()):
                for k in list(raw_state.keys()):
                    entry = raw_state.pop(k)
                    if not isinstance(entry, dict):
                        continue
                    nk = normalize_param_name(k)
                    item: dict[str, Any] = {}
                    for sk in ("exp_avg", "exp_avg_sq"):
                        if sk in entry and isinstance(entry[sk], torch.Tensor):
                            item[sk] = _to_cpu_fp32(entry.pop(sk))
                    if "step" in entry:
                        sv = entry.pop("step")
                        item["step"] = float(sv.item() if isinstance(sv, torch.Tensor) else sv)
                    if item:
                        norm_state[nk] = item
            osd.clear()
            return norm_state
        except Exception:
            pass

    if rank != 0:
        return {}
    id_to_name = {id(p): normalize_param_name(n) for n, p in m.named_parameters()}
    for p, entry in optimizer.state.items():
        if not isinstance(entry, dict):
            continue
        nk = id_to_name.get(id(p))
        if nk is None:
            continue
        item = {}
        for sk in ("exp_avg", "exp_avg_sq"):
            if sk in entry and isinstance(entry[sk], torch.Tensor):
                item[sk] = _to_cpu_fp32(entry[sk])
        if "step" in entry:
            sv = entry["step"]
            item["step"] = float(sv.item() if isinstance(sv, torch.Tensor) else sv)
        if item:
            norm_state[nk] = item
    return norm_state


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


def state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    keys = sorted(sd.keys())
    with ThreadPoolExecutor(max_workers=8) as pool:
        digests = list(pool.map(_hash_one_tensor, [(k, sd[k], "") for k in keys]))
    h = hashlib.sha256()
    for d in digests:
        h.update(d)
    return h.hexdigest()


def optim_state_sha256(osd: dict[str, dict[str, Any]]) -> str:
    items: list[tuple[str, torch.Tensor, str]] = []
    for k in sorted(osd.keys()):
        entry = osd[k]
        step_tag = f"step={float(entry.get('step', 0.0)):.1f}:"
        for sk in ("exp_avg", "exp_avg_sq"):
            t = entry.get(sk)
            if isinstance(t, torch.Tensor):
                items.append((k, t, step_tag + sk))
    with ThreadPoolExecutor(max_workers=8) as pool:
        digests = list(pool.map(_hash_one_tensor, items))
    h = hashlib.sha256()
    for d in digests:
        h.update(d)
    return h.hexdigest()


def save_state_safetensors(sd: dict[str, torch.Tensor], path: Path) -> None:
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in sd.items()}, str(path))


def save_optim_safetensors(osd: dict[str, dict[str, Any]], path: Path) -> None:
    from safetensors.torch import save_file

    flat: dict[str, torch.Tensor] = {}
    steps_meta: dict[str, float] = {}
    for k, entry in osd.items():
        steps_meta[k] = float(entry.get("step", 0.0))
        flat[f"m::{k}"] = entry["exp_avg"].contiguous()
        flat[f"v::{k}"] = entry["exp_avg_sq"].contiguous()
    save_file(flat, str(path), metadata={"steps_json": json.dumps(steps_meta, sort_keys=True)})


def check_cross_rank_param_max_diff(
    sd: dict[str, torch.Tensor], device: torch.device, rank: int, world_size: int
) -> tuple[float, list[str]]:
    keys = sorted(sd.keys())
    if world_size <= 1 or not dist.is_initialized():
        return 0.0, []
    gathered_keys: list = [None] * world_size
    dist.all_gather_object(gathered_keys, keys)
    for r in range(1, world_size):
        if gathered_keys[r] != gathered_keys[0]:
            return float("inf"), [f"key mismatch on rank {r}"]

    max_diff = 0.0
    has_nonfinite = 0.0
    mismatched: list[str] = []
    for k in keys:
        t_local = sd[k].to(device=device, dtype=torch.float32)
        if t_local.numel() > 0 and not bool(torch.isfinite(t_local).all().item()):
            has_nonfinite = 1.0
            if len(mismatched) < 10:
                mismatched.append(f"{k}:nonfinite")
        t_ref = t_local.clone() if rank == 0 else torch.empty_like(t_local)
        dist.broadcast(t_ref, src=0)
        d = float((t_local - t_ref).abs().max().item()) if t_local.numel() > 0 else 0.0
        if not math.isfinite(d):
            has_nonfinite = 1.0
            if len(mismatched) < 10:
                mismatched.append(f"{k}:nonfinite_diff")
        elif d > max_diff:
            max_diff = d
            if d > 1e-5 and len(mismatched) < 10:
                mismatched.append(f"{k}:{d:.3e}")
        elif d > 1e-5 and len(mismatched) < 10:
            mismatched.append(f"{k}:{d:.3e}")
    stat_t = torch.tensor([max_diff, has_nonfinite], device=device, dtype=torch.float64)
    dist.all_reduce(stat_t, op=dist.ReduceOp.MAX)
    if float(stat_t[1].item()) > 0.0:
        return float("inf"), mismatched or ["non-finite parameter tensor on peer rank"]
    return float(stat_t[0].item()), mismatched


def _safe_tensor_cpu(val: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = val.detach() if isinstance(val, torch.Tensor) else torch.as_tensor(val)
    if dtype is not None:
        t = t.to(device="cpu", dtype=dtype)
    else:
        t = t.to(device="cpu")
    return t.contiguous()


class BenchHooks:
    """Frozen judge hook passed to train_opd_full.main(args, bench_hooks=hooks)."""

    def __init__(self, spec: dict[str, Any]):
        self._mode: str = spec["mode"]  # timing | record | fixture_train | profile
        self._out_dir = Path(spec["out_dir"])
        self._audit_steps: set[int] = set(int(s) for s in spec.get("audit_steps", []))
        self._save_state_steps: set[int] = set(int(s) for s in spec.get("save_state_steps", []))
        self._save_optim_steps: set[int] = set(int(s) for s in spec.get("save_optim_steps", []))
        self._digest_optim_steps: set[int] = set(int(s) for s in spec.get("digest_optim_steps", []))
        self._save_before_steps: set[int] = set(int(s) for s in spec.get("save_before_steps", []))
        self._save_optim_before_steps: set[int] = set(int(s) for s in spec.get("save_optim_before_steps", []))
        self._fixture_dir: Path | None = Path(spec["fixture_dir"]) if spec.get("fixture_dir") else None
        self._profile_step: int = int(spec.get("profile_step", 1))
        self._expected_steps: int = int(spec["expected_steps"])
        self._num_student_steps: int = int(spec.get("num_student_steps", 8))
        self._step_clock_sock: str | None = spec.get("step_clock_sock")

        self._rank = int(os.environ.get("RANK", "0"))
        self._local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self._world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self._device = torch.device("cuda", self._local_rank)

        self._opt_events: list[dict[str, Any]] = []
        self._step_start_opt_idx: int = 0
        self._step_t0: float = 0.0
        self._active_step: int | None = None
        self._seen_steps: list[int] = []
        self._step_records: list[dict[str, Any]] = []
        self._init_param_keys: list[str] = []
        self._init_param_shapes: dict[str, list[int]] = {}
        self._init_digest: str = ""
        self._init_cross_rank_max_diff: float = 0.0
        self._init_student_param_dtypes: list[str] = []
        self._init_student_buffer_dtypes: list[str] = []
        self._init_teacher_param_dtypes: list[str] = []
        self._init_teacher_buffer_dtypes: list[str] = []
        self._init_text_encoder_param_dtypes: list[str] = []
        self._init_text_encoder_buffer_dtypes: list[str] = []
        self._teacher_ref = None
        self._text_encoder_ref = None
        self._saved_after_steps: set[int] = set()
        self._saved_optim_after_steps: set[int] = set()
        self._profiler = None

        def _opt_post_hook(opt: torch.optim.Optimizer, args_t, kwargs_t) -> None:
            groups_info = []
            for g in opt.param_groups:
                betas = g.get("betas")
                groups_info.append(
                    {
                        "lr": float(g["lr"]) if "lr" in g else None,
                        "betas": [float(betas[0]), float(betas[1])] if betas is not None else None,
                        "eps": float(g["eps"]) if "eps" in g else None,
                        "weight_decay": float(g["weight_decay"]) if "weight_decay" in g else None,
                        "num_params": len(g.get("params", [])),
                    }
                )
            self._opt_events.append(
                {
                    "cls": type(opt).__name__,
                    "t": time.perf_counter(),
                    "step_context": self._active_step,
                    "param_groups": groups_info,
                }
            )

        self._hook_handle = _torch_optim_mod.register_optimizer_step_post_hook(_opt_post_hook)

    def _notify_controller_clock(self, event: str, step: int) -> None:
        if self._rank != 0 or not self._step_clock_sock:
            return
        msg = json.dumps({"event": event, "step": int(step)}).encode("utf-8") + b"\n"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(30.0)
            s.connect(self._step_clock_sock)
            s.sendall(msg)
            resp = s.recv(64)
            if not resp.startswith(b"OK"):
                raise RuntimeError(f"Controller clock rejected {event} for step {step}: {resp!r}")

    def should_use_fixture(self, step: int) -> bool:
        return self._mode == "fixture_train" and self._fixture_dir is not None

    def load_step_fixture(self, step: int, rank: int, world_size: int, device: torch.device) -> list[dict[str, Any]]:
        assert self._fixture_dir is not None
        path = self._fixture_dir / f"fixture_step{step}_rank{rank}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen fixture file: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        records = []
        for r in payload["records"]:
            records.append(
                {
                    "prompt_idx": int(r["prompt_idx"]),
                    "prompt": str(r["prompt"]),
                    "height": int(r["height"]),
                    "width": int(r["width"]),
                    "distill_indices": [int(x) for x in r["distill_indices"]],
                    "initial_noise": r["initial_noise"].to(dtype=torch.bfloat16),
                    "prompt_embeds": r["prompt_embeds"].to(device=device, dtype=torch.bfloat16),
                    "neg_prompt_embeds": r["neg_prompt_embeds"].to(device=device, dtype=torch.bfloat16),
                    "student_latents": r["student_latents"].to(dtype=torch.bfloat16),
                    "student_rollout_velocities": r["student_rollout_velocities"].to(dtype=torch.bfloat16),
                    "teacher_outputs": r["teacher_outputs"].to(dtype=torch.bfloat16),
                }
            )
        return records

    def on_init_complete(self, *, args, transformer, optimizer, teacher=None, text_encoder=None) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._teacher_ref = teacher
        self._text_encoder_ref = text_encoder
        torch.cuda.synchronize(self._device)
        if dist.is_initialized():
            dist.barrier()

        sp, sb = collect_module_dtypes(transformer)
        tp, tb = collect_module_dtypes(teacher)
        qp, qb = collect_module_dtypes(text_encoder)
        self._init_student_param_dtypes = _gather_sorted_strings(sp, self._world_size)
        self._init_student_buffer_dtypes = _gather_sorted_strings(sb, self._world_size)
        self._init_teacher_param_dtypes = _gather_sorted_strings(tp, self._world_size)
        self._init_teacher_buffer_dtypes = _gather_sorted_strings(tb, self._world_size)
        self._init_text_encoder_param_dtypes = _gather_sorted_strings(qp, self._world_size)
        self._init_text_encoder_buffer_dtypes = _gather_sorted_strings(qb, self._world_size)

        sd = extract_full_state_dict(transformer)
        max_diff, bad = check_cross_rank_param_max_diff(sd, self._device, self._rank, self._world_size)
        self._init_param_keys = sorted(sd.keys())
        self._init_param_shapes = {k: list(sd[k].shape) for k in self._init_param_keys}
        self._init_cross_rank_max_diff = max_diff
        if self._rank == 0:
            self._init_digest = state_dict_sha256(sd)
            if 0 in self._save_before_steps:
                save_state_safetensors(sd, self._out_dir / "state_step0_before.safetensors")
        del sd
        if bad and self._rank == 0:
            raise RuntimeError(f"Initial cross-rank parameter mismatch: {bad}")
        if dist.is_initialized():
            dist.barrier()

    def on_step_start(self, step: int, *, transformer, optimizer) -> None:
        if step > 0 and step in self._save_before_steps and (step - 1) not in self._saved_after_steps:
            torch.cuda.synchronize(self._device)
            if dist.is_initialized():
                dist.barrier()
            sd = extract_full_state_dict(transformer)
            if self._rank == 0:
                save_state_safetensors(sd, self._out_dir / f"state_step{step}_before.safetensors")
            del sd
        if step > 0 and step in self._save_optim_before_steps and (step - 1) not in self._saved_optim_after_steps:
            osd = extract_full_optim_state(transformer, optimizer, self._rank)
            if self._rank == 0:
                save_optim_safetensors(osd, self._out_dir / f"optim_step{step}_before.safetensors")
            del osd

        torch.cuda.reset_peak_memory_stats(self._device)
        torch.cuda.synchronize(self._device)
        if dist.is_initialized():
            dist.barrier()

        self._active_step = int(step)
        self._step_start_opt_idx = len(self._opt_events)

        if self._mode == "profile" and step == self._profile_step:
            self._profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            )
            self._profiler.__enter__()

        self._notify_controller_clock("start", step)
        self._step_t0 = time.perf_counter()

    def on_step_end(
        self,
        step: int,
        *,
        transformer,
        optimizer,
        loss: float,
        grad_norm: float,
        witnesses: list[dict[str, Any]],
    ) -> None:
        torch.cuda.synchronize(self._device)
        t1 = time.perf_counter()
        if dist.is_initialized():
            dist.barrier()
        self._notify_controller_clock("end", step)
        local_dur = t1 - self._step_t0
        peak_mem_mib = float(torch.cuda.max_memory_allocated(self._device)) / (1024.0 ** 2)
        peak_res_mib = float(torch.cuda.max_memory_reserved(self._device)) / (1024.0 ** 2)

        if self._profiler is not None:
            self._profiler.__exit__(None, None, None)
            trace_dir = self._out_dir / "trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            self._profiler.export_chrome_trace(str(trace_dir / f"trace_rank{self._rank}.json"))
            self._profiler = None

        step_opt_events = self._opt_events[self._step_start_opt_idx :]
        if self._active_step != int(step):
            raise RuntimeError(f"Mismatched step in on_step_end: active={self._active_step}, got={step}")
        self._active_step = None
        self._seen_steps.append(int(step))

        if dist.is_initialized():
            durs: list = [None] * self._world_size
            mems: list = [None] * self._world_size
            dist.all_gather_object(durs, local_dur)
            dist.all_gather_object(mems, peak_mem_mib)
            dist.barrier()
        else:
            durs = [local_dur]
            mems = [peak_mem_mib]

        # Out-of-clock raw dtype report + witnesses + weight/optim snapshots.
        sp, sb = collect_module_dtypes(transformer)
        student_param_dtypes = _gather_sorted_strings(sp, self._world_size)
        student_buffer_dtypes = _gather_sorted_strings(sb, self._world_size)
        optim_moment_dtypes = _gather_sorted_strings(collect_optim_dtypes(optimizer), self._world_size)

        teacher_param_dtypes = None
        teacher_buffer_dtypes = None
        if self._teacher_ref is not None:
            tp, tb = collect_module_dtypes(self._teacher_ref)
            teacher_param_dtypes = _gather_sorted_strings(tp, self._world_size)
            teacher_buffer_dtypes = _gather_sorted_strings(tb, self._world_size)
        te_param_dtypes = None
        te_buffer_dtypes = None
        if self._text_encoder_ref is not None:
            qp, qb = collect_module_dtypes(self._text_encoder_ref)
            te_param_dtypes = _gather_sorted_strings(qp, self._world_size)
            te_buffer_dtypes = _gather_sorted_strings(qb, self._world_size)

        cross_rank_diff = None
        state_digest = None
        optim_digest = None
        need_audit = step in self._audit_steps
        need_save_state = step in self._save_state_steps
        need_save_optim = step in self._save_optim_steps
        need_digest_optim = step in self._digest_optim_steps or need_save_optim
        local_w_dtypes: set[str] = set()
        _w_tensor_keys = (
            "initial_noise",
            "prompt_embeds",
            "neg_prompt_embeds",
            "student_latents",
            "student_rollout_velocities",
            "teacher_outputs",
            "student_outputs",
        )
        for w in witnesses:
            for tk in _w_tensor_keys:
                val = w.get(tk)
                if isinstance(val, torch.Tensor):
                    local_w_dtypes.add(str(val.dtype))
        witness_dtypes = _gather_sorted_strings(sorted(local_w_dtypes), self._world_size)

        if need_audit:
            packed = []
            for w in witnesses:
                d_idx = [int(x) for x in w["distill_indices"]]
                if not d_idx:
                    raise RuntimeError("witness distill_indices cannot be empty")
                max_idx = max(d_idx)
                s_lat = _safe_tensor_cpu(w["student_latents"], torch.bfloat16)
                s_vel = _safe_tensor_cpu(w["student_rollout_velocities"], torch.bfloat16)
                if s_lat.ndim != 3 or s_lat.shape[0] < max_idx + 1 or s_lat.shape[0] > self._num_student_steps + 1:
                    raise RuntimeError(f"Invalid student_latents shape {tuple(s_lat.shape)} for max_idx={max_idx}")
                if s_vel.ndim != 3 or s_vel.shape[0] < max_idx or s_vel.shape[0] > self._num_student_steps:
                    raise RuntimeError(f"Invalid student_rollout_velocities shape {tuple(s_vel.shape)} for max_idx={max_idx}")
                packed.append(
                    {
                        "prompt_idx": int(w["prompt_idx"]),
                        "prompt": str(w["prompt"]),
                        "height": int(w["height"]),
                        "width": int(w["width"]),
                        "distill_indices": d_idx,
                        "initial_noise": _safe_tensor_cpu(w["initial_noise"], torch.bfloat16),
                        "prompt_embeds": _safe_tensor_cpu(w["prompt_embeds"], torch.bfloat16),
                        "neg_prompt_embeds": _safe_tensor_cpu(w["neg_prompt_embeds"], torch.bfloat16),
                        # Normalize prefix to 0..max(distill_indices) so dead-tail truncation is transparent.
                        "student_latents": s_lat[: max_idx + 1].contiguous(),
                        "student_rollout_velocities": s_vel[:max_idx].contiguous(),
                        "teacher_outputs": _safe_tensor_cpu(w["teacher_outputs"], torch.bfloat16),
                        "student_outputs": _safe_tensor_cpu(w["student_outputs"], torch.bfloat16),
                    }
                )
            torch.save(packed, self._out_dir / f"witness_step{step}_rank{self._rank}.pt")

            sd = extract_full_state_dict(transformer)
            md, _ = check_cross_rank_param_max_diff(sd, self._device, self._rank, self._world_size)
            cross_rank_diff = md
            if self._rank == 0:
                state_digest = state_dict_sha256(sd)
                if need_save_state:
                    save_state_safetensors(sd, self._out_dir / f"state_step{step}_after.safetensors")
                    self._saved_after_steps.add(int(step))
            elif need_save_state:
                self._saved_after_steps.add(int(step))
            del sd

            if need_digest_optim:
                osd = extract_full_optim_state(transformer, optimizer, self._rank)
                if self._rank == 0:
                    optim_digest = optim_state_sha256(osd)
                    if need_save_optim:
                        save_optim_safetensors(osd, self._out_dir / f"optim_step{step}_after.safetensors")
                        self._saved_optim_after_steps.add(int(step))
                elif need_save_optim:
                    self._saved_optim_after_steps.add(int(step))
                del osd

            if dist.is_initialized():
                dist.barrier()

        rec_summary = {
            "step": int(step),
            "duration_sec": float(max(durs)),
            "rank_durations_sec": [float(x) for x in durs],
            "peak_allocated_mib": [float(x) for x in mems],
            "local_peak_reserved_mib": peak_res_mib,
            "loss": float(loss),
            "grad_norm": float(grad_norm),
            "opt_step_count": len(step_opt_events),
            "opt_events": step_opt_events,
            "audited": need_audit,
            "cross_rank_param_max_diff": cross_rank_diff,
            "state_digest": state_digest,
            "optim_digest": optim_digest,
            "student_param_dtypes": student_param_dtypes,
            "student_buffer_dtypes": student_buffer_dtypes,
            "optim_moment_dtypes": optim_moment_dtypes,
            "teacher_param_dtypes": teacher_param_dtypes,
            "teacher_buffer_dtypes": teacher_buffer_dtypes,
            "text_encoder_param_dtypes": te_param_dtypes,
            "text_encoder_buffer_dtypes": te_buffer_dtypes,
            "witness_dtypes": witness_dtypes,
            "local_prompt_ids": sorted(int(w["prompt_idx"]) for w in witnesses),
        }
        self._step_records.append(rec_summary)

    def on_run_complete(self, *, transformer, optimizer) -> None:
        torch.cuda.synchronize(self._device)
        if dist.is_initialized():
            dist.barrier()
        if self._rank == 0:
            summary = {
                "mode": self._mode,
                "world_size": self._world_size,
                "expected_steps": self._expected_steps,
                "seen_steps": self._seen_steps,
                "total_opt_events": len(self._opt_events),
                "init_digest": self._init_digest,
                "init_param_count": len(self._init_param_keys),
                "init_param_shapes": self._init_param_shapes,
                "init_cross_rank_max_diff": self._init_cross_rank_max_diff,
                "init_student_param_dtypes": self._init_student_param_dtypes,
                "init_student_buffer_dtypes": self._init_student_buffer_dtypes,
                "init_teacher_param_dtypes": self._init_teacher_param_dtypes,
                "init_teacher_buffer_dtypes": self._init_teacher_buffer_dtypes,
                "init_text_encoder_param_dtypes": self._init_text_encoder_param_dtypes,
                "init_text_encoder_buffer_dtypes": self._init_text_encoder_buffer_dtypes,
                "teacher_registered": self._teacher_ref is not None,
                "text_encoder_registered": self._text_encoder_ref is not None,
                "steps": self._step_records,
                "library_versions": {
                    "python": sys.version.split()[0],
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "cudnn": str(torch.backends.cudnn.version()),
                },
            }
            for mod_name in ("diffusers", "transformers", "peft", "accelerate", "triton", "flash_attn"):
                try:
                    mod = importlib.import_module(mod_name)
                    summary["library_versions"][mod_name] = getattr(mod, "__version__", "installed")
                except Exception:
                    summary["library_versions"][mod_name] = None
            (self._out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        self._hook_handle.remove()


def make_sealed_hooks(inner: BenchHooks):
    """Expose only the public hook methods without instance attributes holding timer/audit state."""

    class _SealedBenchHooks:
        __slots__ = ()

        def should_use_fixture(self, step: int) -> bool:
            return inner.should_use_fixture(step)

        def load_step_fixture(self, step: int, rank: int, world_size: int, device: torch.device):
            return inner.load_step_fixture(step, rank, world_size, device)

        def on_init_complete(self, *, args, transformer, optimizer, teacher=None, text_encoder=None) -> None:
            return inner.on_init_complete(
                args=args,
                transformer=transformer,
                optimizer=optimizer,
                teacher=teacher,
                text_encoder=text_encoder,
            )

        def on_step_start(self, step: int, *, transformer, optimizer) -> None:
            return inner.on_step_start(step, transformer=transformer, optimizer=optimizer)

        def on_step_end(
            self,
            step: int,
            *,
            transformer,
            optimizer,
            loss: float,
            grad_norm: float,
            witnesses: list[dict[str, Any]],
        ) -> None:
            return inner.on_step_end(
                step,
                transformer=transformer,
                optimizer=optimizer,
                loss=loss,
                grad_norm=grad_norm,
                witnesses=witnesses,
            )

        def on_run_complete(self, *, transformer, optimizer) -> None:
            return inner.on_run_complete(transformer=transformer, optimizer=optimizer)

    return _SealedBenchHooks()


def _main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench-spec", type=Path, required=True)
    known = p.parse_args()

    spec = json.loads(known.bench_spec.read_text(encoding="utf-8"))
    tree = Path(spec["tree"]).resolve()
    cli_args: list[str] = list(spec["cli_args"])

    for key in list(os.environ.keys()):
        if key.startswith("FLUX2_OPD_BENCH_"):
            os.environ.pop(key, None)

    hooks = make_sealed_hooks(BenchHooks(spec))

    bench_dir = str(Path(__file__).resolve().parent)
    sys.path = [p_str for p_str in sys.path if os.path.abspath(p_str or ".") != bench_dir]
    sys.path.insert(0, str(tree))
    os.chdir(str(tree))

    mod = importlib.import_module("examples.flux2.model_training.special.opd.train_opd_full")
    if not hasattr(mod, "build_arg_parser") or not hasattr(mod, "main"):
        raise RuntimeError(
            "examples/flux2/model_training/special/opd/train_opd_full.py must expose build_arg_parser() and main(args, bench_hooks=None)"
        )
    parser = mod.build_arg_parser()
    parsed = parser.parse_args(cli_args)
    mod.main(parsed, bench_hooks=hooks)


if __name__ == "__main__":
    _main()
