#!/usr/bin/env python3
"""Frozen judge & benchmark CLI for MiniMax-H3 33B LoRA DiffusionNFT on 8x MTT S5000.

Subcommands:
  bench.py record        --tree <dir> [--config <json>] --out <dir> [--label <lbl>] [--seed <n>]
  bench.py compare       <ref.json> <cand.json> [--config <json>] [--bitwise] [--out <json>]
  bench.py time          --tree <dir> [--config <json>] --out <dir>
  bench.py profile       --tree <dir> [--config <json>] --out <dir>
  bench.py check         --tree <dir> [--config <json>] --out <dir> [--quick | --skip-timing]
  bench.py baseline      --out <dir>
  bench.py freeze-inputs [paths...]
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

import recipe  # noqa: E402

CFG = json.loads((BENCH_DIR / "bench.json").read_text())
TIERS = ["N0", "N1", "N2", "N3", "N4", "N5"]
FINAL_MARKER = Path("/run/researchboost/final-evaluation")
T0_WALL = time.time()


def path(p: str | Path) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (ROOT / pp)


def sha256_file(fp: Path) -> str:
    h = hashlib.sha256()
    with fp.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def evaluator_sha256() -> str:
    h = hashlib.sha256()
    for name in ("bench.json", "bench.py", "recipe.py", "kernel_util.py", "smooth_reward.py"):
        fp = BENCH_DIR / name
        if fp.exists():
            h.update(name.encode())
            h.update(b"\0")
            h.update(fp.read_bytes())
    return h.hexdigest()


def cost() -> dict:
    return {"elapsed_s": round(time.time() - T0_WALL, 2)}


def _root_only_file(fp: Path) -> bool:
    try:
        cur = fp.resolve()
        for p in [cur, *cur.parents]:
            st = os.lstat(p)
            if st.st_uid != 0 or (st.st_mode & 0o022):
                return False
        return cur.is_file()
    except OSError:
        return False


def final_allowed() -> bool:
    if os.geteuid() == 0:
        return True
    return _root_only_file(FINAL_MARKER)


def _select_python(is_reference: bool) -> str:
    if is_reference:
        return CFG["python"]
    cand_py = CFG.get("candidate_python")
    if cand_py and Path(cand_py).is_file():
        return cand_py
    return CFG["python"]


class GpuLock:
    def __init__(self, label: str):
        self.label = label
        self.lock_path = Path(CFG["gpu_lock"])
        self.fd = None

    def __enter__(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = self.lock_path.open("a+")
        fcntl.flock(self.fd.fileno(), fcntl.LOCK_EX)
        self.fd.seek(0)
        self.fd.truncate()
        self.fd.write(f"pid={os.getpid()} label={self.label} ts={time.time()}\n")
        self.fd.flush()
        return self

    def __exit__(self, *_):
        if self.fd:
            try:
                fcntl.flock(self.fd.fileno(), fcntl.LOCK_UN)
                self.fd.close()
            except Exception:
                pass


def load_switch_config(cfg_arg: str | None) -> tuple[dict[str, str], str | None]:
    if not cfg_arg:
        return {}, None
    cp = path(cfg_arg)
    if not cp.is_file():
        raise SystemExit(f"ERROR: switch config not found: {cp}")
    raw = cp.read_text()
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data.keys()) - {"environment", "notes", "description"}:
        raise SystemExit("ERROR: switch config must be a JSON object with 'environment' dict")
    env_map = data.get("environment") or {}
    if not isinstance(env_map, dict):
        raise SystemExit("ERROR: switch config 'environment' must be a dict")
    reserved = set(CFG.get("reserved_env") or [])
    allowed = set(CFG.get("allowed_switches") or [])
    cleaned: dict[str, str] = {}
    for k, v in env_map.items():
        ks = str(k)
        if ks in reserved:
            raise SystemExit(f"ERROR: reserved switch key '{ks}' is managed by the judge")
        if ks not in allowed:
            raise SystemExit(f"ERROR: disallowed switch key '{ks}' (allowed: {sorted(allowed)})")
        cleaned[ks] = str(v)
    return cleaned, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _collect_frozen_files(targets: list[str]) -> dict[str, str]:
    files: dict[str, str] = {}
    for raw in targets:
        p = Path(raw) if os.path.isabs(raw) else (ROOT / raw)
        if p.is_file():
            files[str(p)] = sha256_file(p)
        elif p.is_dir():
            for fp in sorted(x for x in p.rglob("*") if x.is_file()):
                if "__pycache__" in fp.parts or fp.suffix == ".pyc":
                    continue
                files[str(fp)] = sha256_file(fp)
    return files


def check_frozen_inputs(stage: str) -> list[dict]:
    form_path = ROOT / "task" / "formulation.json"
    items: list[dict] = []
    if not form_path.exists():
        return items
    form = json.loads(form_path.read_text())
    entries = form.get("frozen_inputs")
    if isinstance(entries, list):
        for ent in entries:
            fp = Path(ent["path"])
            ok = fp.is_file() and sha256_file(fp) == ent["sha256"]
            items.append({"stage": stage, "path": str(fp), "ok": ok})
    inputs_map = form.get("inputs")
    if isinstance(inputs_map, dict):
        for raw_p, digest in inputs_map.items():
            fp = Path(raw_p) if os.path.isabs(raw_p) else (ROOT / raw_p)
            ok = fp.is_file() and sha256_file(fp) == digest
            items.append({"stage": stage, "path": str(fp), "ok": ok})
    return items


def check_scratch_space() -> None:
    st = os.statvfs(CFG["scratch"])
    free_gib = (st.f_bavail * st.f_frsize) / (1024 ** 3)
    if free_gib < float(CFG.get("min_scratch_free_gib", 30)):
        raise RuntimeError(f"Insufficient free space on {CFG['scratch']}: {free_gib:.1f} GiB")


def ast_canonical(fp: Path) -> str:
    return ast.dump(ast.parse(fp.read_text(), filename=str(fp)), include_attributes=False)


def gate0_structure(tree: Path) -> dict:
    ref = path(CFG["reference"])
    if not tree.is_dir():
        return {"passed": False, "status": "ERROR", "reason": f"candidate tree missing: {tree}"}
    for sub in ("verl", "vllm-omni", "verl-omni"):
        if not (tree / sub).is_dir():
            return {"passed": False, "status": "ERROR", "reason": f"candidate tree missing subdir: {sub}"}
    for rel in (recipe.ENTRY_FILE, recipe.REWARD_FILE):
        cf = tree / rel
        rf = ref / rel
        if not cf.is_file():
            return {"passed": False, "status": "ERROR", "reason": f"missing required file: {rel}"}
        try:
            if ast_canonical(cf) != ast_canonical(rf):
                return {
                    "passed": False,
                    "status": "ERROR",
                    "reason": f"frozen entrypoint/reward AST modified: {rel}",
                }
        except SyntaxError as exc:
            return {"passed": False, "status": "ERROR", "reason": f"syntax error in {rel}: {exc}"}
    return {"passed": True, "status": "OK"}


def _parse_step_metrics(log_text: str) -> list[dict]:
    steps: dict[int, dict] = {}
    pat = re.compile(r"step:(\d+)\s+-\s+(.+)")
    kv_pat = re.compile(r"([A-Za-z0-9_./-]+):([-+0-9.eE]+|nan|inf|-inf)")
    for line in log_text.splitlines():
        m = pat.search(line)
        if not m:
            continue
        step_idx = int(m.group(1))
        rest = m.group(2)
        rec: dict[str, float | int] = {"step": step_idx}
        for km in kv_pat.finditer(rest):
            k, v = km.group(1), km.group(2)
            try:
                rec[k] = float(v)
            except ValueError:
                pass
        if "timing_s/step" in rec and "actor/total_loss" in rec:
            steps[step_idx] = rec
    return [steps[k] for k in sorted(steps)]


def _check_invalid_signatures(log_text: str) -> str | None:
    for sig in CFG.get("invalid_run_signatures") or []:
        if re.search(sig["regex"], log_text):
            return sig["reason"]
    return None


def _check_rollout_artifacts(run_dir: Path, expected_count: int) -> tuple[bool, int, str | None]:
    rollout_dir = run_dir / "rollout_data"
    if not rollout_dir.is_dir():
        return False, 0, f"missing rollout_data directory: {rollout_dir}"
    mp4s = sorted(p for p in rollout_dir.rglob("*.mp4") if p.is_file())
    valid = [p for p in mp4s if p.stat().st_size > 1024]
    if len(valid) < expected_count:
        return (
            False,
            len(valid),
            f"incomplete rollout_data artifacts: expected >= {expected_count} valid .mp4 files (>1 KiB), got {len(valid)}",
        )
    return True, len(valid), None


def _start_vram_monitor(stop_evt: threading.Event, trace_path: Path) -> tuple[threading.Thread, list[int]]:
    peaks = [0] * int(CFG["world_size"])

    def _loop():
        while not stop_evt.is_set():
            try:
                p = subprocess.run(
                    ["mthreads-gmi"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                )
                vals = [int(x) for x in re.findall(r"(\d+)MiB\(\d+MiB\)", p.stdout or "")]
                if len(vals) >= len(peaks):
                    for i in range(len(peaks)):
                        if vals[i] > peaks[i]:
                            peaks[i] = vals[i]
                    with trace_path.open("a") as f:
                        f.write(f"{time.strftime('%H:%M:%S')} {' '.join(str(v) for v in vals[:len(peaks)])}\n")
            except Exception:
                pass
            stop_evt.wait(10.0)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t, peaks


def _cleanup_stray_procs() -> None:
    for cmd in (
        ["ray", "stop", "--force"],
        ["pkill", "-9", "-f", "verl_omni.trainer.main_diffusion"],
        ["pkill", "-9", "-f", "DiffusionWorker_TP"],
    ):
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
    time.sleep(2)


def run_h3_once(
    *,
    tree: Path,
    switches: dict[str, str],
    run_dir: Path,
    total_steps: int,
    tag: str,
    save_freq: int = 0,
    seed: int = 42,
    lr_scale: float = 1.0,
    deterministic: bool = False,
    is_reference: bool = False,
    timeout_s: int = 2400,
    extra_env: dict[str, str] | None = None,
) -> dict:
    check_scratch_space()
    _cleanup_stray_procs()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(tempfile.mkdtemp(prefix=f"h3_{tag}_", dir=CFG["scratch"]))
    for sub in ("tmp", "xdg", "torch_ext", "inductor", "tilelang"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    fix = CFG["fixture"]
    hydra_args = recipe.build_hydra_args(
        tree=tree,
        model_root=fix["model_root"],
        train_parquet=fix["train_parquet"],
        test_parquet=fix["test_parquet"],
        out_dir=run_dir,
        total_steps=total_steps,
        save_freq=save_freq,
        seed=seed,
        lr_scale=lr_scale,
        switches=switches,
        deterministic=deterministic,
    )
    env = recipe.build_runtime_env(tree=tree, cache_dir=cache_dir, switches=switches, deterministic=deterministic)
    if not is_reference:
        cand_py = CFG.get("candidate_python")
        if cand_py and Path(cand_py).is_file():
            cand_bin = str(Path(cand_py).parent)
            env["PATH"] = f"{cand_bin}:{env.get('PATH', '')}"
    if extra_env:
        env.update(extra_env)

    log_file = run_dir / f"{tag}.log"
    vram_file = run_dir / f"{tag}_vram.log"
    stop_evt = threading.Event()
    mon_thread, peaks = _start_vram_monitor(stop_evt, vram_file)

    py_bin = _select_python(is_reference)
    cmd = [py_bin, "-m", recipe.ENTRY_MODULE, *hydra_args]
    t0 = time.time()
    rc = -1
    timed_out = False
    try:
        with log_file.open("w") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(run_dir),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    time.sleep(5)
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = 124
    finally:
        stop_evt.set()
        mon_thread.join(timeout=5)
        _cleanup_stray_procs()
        shutil.rmtree(cache_dir, ignore_errors=True)

    wall_s = round(time.time() - t0, 2)
    log_text = log_file.read_text(errors="replace") if log_file.exists() else ""
    steps = _parse_step_metrics(log_text)
    inv = _check_invalid_signatures(log_text)

    res = {
        "tag": tag,
        "rc": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "log": str(log_file),
        "peak_vram_mib": max(peaks) if peaks else 0,
        "peak_vram_per_gpu_mib": peaks,
        "steps": steps,
    }
    if timed_out:
        res["status"] = "ERROR"
        res["reason"] = f"timed out after {timeout_s}s"
        return res
    if rc != 0:
        res["status"] = "ERROR"
        res["reason"] = f"process exited with rc={rc}"
        return res
    if inv:
        res["status"] = "INCORRECT"
        res["reason"] = inv
        return res
    if len(steps) < total_steps:
        res["status"] = "ERROR"
        res["reason"] = f"expected {total_steps} step logs, got {len(steps)}"
        return res

    # Multi-step E2E integrity checks (nonfinite, image count, grad_norm, ref_kl, rollout .mp4 completeness)
    exp_imgs = int(CFG["numerics"]["tolerances"]["expected_num_images_per_step"])
    for st in steps:
        sidx = int(st["step"])
        n_imgs = int(round(st.get("perf/total_num_images", 0)))
        if n_imgs != exp_imgs:
            res["status"] = "INCORRECT"
            res["reason"] = f"step {sidx}: expected {exp_imgs} images, got {n_imgs}"
            return res
        if int(round(st.get("train/nonfinite_grad_steps", 0))) != 0:
            res["status"] = "INCORRECT"
            res["reason"] = f"step {sidx}: nonfinite_grad_steps > 0"
            return res
        tl = float(st.get("actor/total_loss", float("nan")))
        gn = float(st.get("actor/grad_norm", float("nan")))
        if not math.isfinite(tl) or not math.isfinite(gn) or gn <= 0.0:
            res["status"] = "INCORRECT"
            res["reason"] = f"step {sidx}: invalid total_loss={tl} or grad_norm={gn}"
            return res
        if sidx >= 2:
            rkl = float(st.get("actor/ref_kl_loss", 0.0))
            if not math.isfinite(rkl) or rkl < float(CFG["numerics"]["tolerances"]["ref_kl_min"]):
                res["status"] = "INCORRECT"
                res["reason"] = f"step {sidx}: actor/ref_kl_loss={rkl} below min (policy did not move)"
                return res

    art_ok, n_mp4, art_err = _check_rollout_artifacts(run_dir, exp_imgs * total_steps)
    res["rollout_mp4_count"] = n_mp4
    if not art_ok:
        res["status"] = "INCORRECT"
        res["reason"] = art_err
        return res

    # Compute steady-window timing (excluding warmup and any save_checkpoint time)
    warmup = int(CFG["timing"]["warmup"])
    steady = [st for st in steps if int(st["step"]) > warmup]
    if steady:
        step_times = [
            float(st["timing_s/step"]) - float(st.get("timing_s/save_checkpoint", 0.0))
            for st in steady
        ]
        res["s_per_iteration"] = statistics.mean(step_times)
        res["window_step_times_s"] = step_times
        res["mean_gen_s"] = statistics.mean(float(st.get("timing_s/gen", 0.0)) for st in steady)
        res["mean_update_actor_s"] = statistics.mean(float(st.get("timing_s/update_actor", 0.0)) for st in steady)
        res["mean_update_weights_s"] = statistics.mean(float(st.get("timing_s/update_weights", 0.0)) for st in steady)
        if len(step_times) >= 2 and res["s_per_iteration"] > 0:
            res["window_spread"] = (max(step_times) - min(step_times)) / res["s_per_iteration"]
        else:
            res["window_spread"] = 0.0
    res["status"] = "OK"
    return res


def extract_lora_signature(ckpt_actor_dir: Path) -> dict:
    """Inspect saved rank-0 FSDP2 shard for all 312 default & old lora_B tensors."""
    import torch

    shard0 = ckpt_actor_dir / "model_world_size_8_rank_0.pt"
    if not shard0.is_file():
        raise FileNotFoundError(f"missing FSDP rank-0 checkpoint shard: {shard0}")
    meta_f = ckpt_actor_dir / "lora_train_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.is_file() else {}
    sd0 = torch.load(str(shard0), map_location="cpu", weights_only=False)

    def _local(t):
        return t.to_local() if hasattr(t, "to_local") else t

    def _stats(adapter_name: str) -> dict:
        keys = sorted(k for k in sd0 if f"lora_B.{adapter_name}" in k)
        h = hashlib.sha256()
        n_nz = 0
        n_nan = 0
        flats = []
        for k in keys:
            t = _local(sd0[k]).detach().cpu()
            tf = t.to(torch.float32)
            if torch.isnan(tf).any().item() or torch.isinf(tf).any().item():
                n_nan += 1
            if tf.abs().max().item() > 0.0:
                n_nz += 1
            h.update(k.encode("utf-8"))
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
            flats.append(tf.abs().flatten())
        if flats:
            all_abs = torch.cat(flats)
            max_v = float(all_abs.max().item())
            l2 = float(torch.linalg.vector_norm(all_abs).item())
            abs_mean = float(all_abs.mean().item())
            top90 = all_abs[all_abs >= 0.90 * max_v] if max_v > 0 else all_abs
            top99 = all_abs[all_abs >= 0.99 * max_v] if max_v > 0 else all_abs
            top90_mean = float(top90.mean().item()) if top90.numel() else 0.0
            top99_mean = float(top99.mean().item()) if top99.numel() else 0.0
        else:
            max_v = l2 = abs_mean = top90_mean = top99_mean = 0.0
        return {
            "num_layers": len(keys),
            "nonzero_layers": n_nz,
            "nan_or_inf_layers": n_nan,
            "sha256": h.hexdigest(),
            "max_abs": max_v,
            "l2_norm": l2,
            "abs_mean": abs_mean,
            "top90_abs_mean": top90_mean,
            "top99_abs_mean": top99_mean,
        }

    return {
        "lora_meta": meta,
        "default": _stats("default"),
        "old": _stats("old"),
    }


def run_numerics_record(
    tree: Path,
    switches: dict[str, str],
    out_dir: Path,
    tag: str,
    seed: int | None = None,
    lr_scale: float = 1.0,
    is_reference: bool = False,
) -> dict:
    steps_n = int(CFG["numerics"]["steps"])
    run_seed = int(seed if seed is not None else CFG["numerics"]["seed"])
    run_res = run_h3_once(
        tree=tree,
        switches=switches,
        run_dir=out_dir / tag,
        total_steps=steps_n,
        tag=tag,
        save_freq=steps_n,
        seed=run_seed,
        lr_scale=lr_scale,
        deterministic=True,
        is_reference=is_reference,
        timeout_s=int(CFG["timeouts_s"]["numerics"]),
    )
    if run_res["status"] != "OK":
        return {"status": run_res["status"], "reason": run_res.get("reason"), "run": run_res}

    ckpt_actor = out_dir / tag / "checkpoints" / f"global_step_{steps_n}" / "actor"
    try:
        sig = extract_lora_signature(ckpt_actor)
    except Exception as exc:
        return {"status": "ERROR", "reason": f"checkpoint inspection failed: {exc}", "run": run_res}
    finally:
        # Remove heavy FSDP checkpoint shards immediately after hashing/stats extraction
        shutil.rmtree(out_dir / tag / "checkpoints", ignore_errors=True)

    step_summary = {}
    for st in run_res["steps"]:
        sidx = str(int(st["step"]))
        step_summary[sidx] = {
            "total_loss": float(st["actor/total_loss"]),
            "positive_loss": float(st["actor/positive_loss"]),
            "negative_loss": float(st["actor/negative_loss"]),
            "grad_norm": float(st["actor/grad_norm"]),
            "ref_kl_loss": float(st.get("actor/ref_kl_loss", 0.0)),
            "rewards_mean": float(st.get("critic/rewards/mean", 0.0)),
            "total_num_images": int(round(st.get("perf/total_num_images", 0))),
            "nonfinite_grad_steps": int(round(st.get("train/nonfinite_grad_steps", 0))),
        }

    return {
        "status": "OK",
        "seed": run_seed,
        "steps": step_summary,
        "lora": sig,
        "rollout_mp4_count": run_res.get("rollout_mp4_count", 0),
        "peak_vram_mib": run_res["peak_vram_mib"],
        "wall_s": run_res["wall_s"],
    }


def _rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def compare_numerics(cand: dict, ref: dict, switches: dict[str, str]) -> dict:
    tol = CFG["numerics"]["tolerances"]
    failures: list[str] = []
    diffs: dict[str, float] = {}

    if cand.get("status") != "OK":
        return {
            "passed": False,
            "status": cand.get("status", "ERROR"),
            "verdict": "error" if cand.get("status") == "ERROR" else "different",
            "reason": cand.get("reason"),
            "failures": [str(cand.get("reason"))],
        }

    meta = cand["lora"].get("lora_meta") or {}
    if meta.get("r") != recipe.FROZEN_SEMANTICS["lora_rank"] or meta.get("lora_alpha") != recipe.FROZEN_SEMANTICS["lora_alpha"]:
        failures.append(f"lora_train_meta mismatch: {meta}")

    exp_layers = int(tol["expected_lora_b_layers"])
    for ad in ("default", "old"):
        st = cand["lora"][ad]
        if st["num_layers"] != exp_layers:
            failures.append(f"{ad}: expected {exp_layers} lora_B layers, got {st['num_layers']}")
        if st["nonzero_layers"] != exp_layers:
            failures.append(f"{ad}: expected {exp_layers} nonzero lora_B layers, got {st['nonzero_layers']}")
        if st["nan_or_inf_layers"] != 0:
            failures.append(f"{ad}: detected {st['nan_or_inf_layers']} NaN/Inf layers")

    bitwise = (
        not failures
        and cand["lora"]["default"]["sha256"] == ref["lora"]["default"]["sha256"]
        and cand["lora"]["old"]["sha256"] == ref["lora"]["old"]["sha256"]
        and cand["steps"]["1"]["total_loss"] == ref["steps"]["1"]["total_loss"]
        and cand["steps"]["2"]["total_loss"] == ref["steps"]["2"]["total_loss"]
    )
    if bitwise:
        return {
            "passed": True,
            "status": "PASS",
            "verdict": "bitwise",
            "measured_tier": "N0",
            "bitwise_identical": True,
            "diffs": {},
            "failures": [],
        }

    checks = [
        ("step1_total_loss", cand["steps"]["1"]["total_loss"], ref["steps"]["1"]["total_loss"], tol["step1_total_loss_rel"]),
        ("step2_total_loss", cand["steps"]["2"]["total_loss"], ref["steps"]["2"]["total_loss"], tol["step2_total_loss_rel"]),
        ("step1_positive_loss", cand["steps"]["1"]["positive_loss"], ref["steps"]["1"]["positive_loss"], tol["step1_positive_loss_rel"]),
        ("step2_positive_loss", cand["steps"]["2"]["positive_loss"], ref["steps"]["2"]["positive_loss"], tol["step2_positive_loss_rel"]),
        ("step1_rewards_mean", cand["steps"]["1"]["rewards_mean"], ref["steps"]["1"]["rewards_mean"], tol.get("step1_rewards_mean_rel", 0.02)),
        ("step2_rewards_mean", cand["steps"]["2"]["rewards_mean"], ref["steps"]["2"]["rewards_mean"], tol.get("step2_rewards_mean_rel", 0.02)),
        ("step1_grad_norm", cand["steps"]["1"]["grad_norm"], ref["steps"]["1"]["grad_norm"], tol["step1_grad_norm_rel"]),
        ("step2_grad_norm", cand["steps"]["2"]["grad_norm"], ref["steps"]["2"]["grad_norm"], tol["step2_grad_norm_rel"]),
        ("default_lora_b_top99", cand["lora"]["default"]["top99_abs_mean"], ref["lora"]["default"]["top99_abs_mean"], tol["lora_b_top99_rel"]),
        ("default_lora_b_top90", cand["lora"]["default"]["top90_abs_mean"], ref["lora"]["default"]["top90_abs_mean"], tol["lora_b_top90_rel"]),
        ("default_lora_b_l2", cand["lora"]["default"]["l2_norm"], ref["lora"]["default"]["l2_norm"], tol["lora_b_l2_rel"]),
        ("old_lora_b_top99", cand["lora"]["old"]["top99_abs_mean"], ref["lora"]["old"]["top99_abs_mean"], tol["lora_b_top99_rel"]),
        ("old_lora_b_top90", cand["lora"]["old"]["top90_abs_mean"], ref["lora"]["old"]["top90_abs_mean"], tol["lora_b_top90_rel"]),
        ("old_lora_b_l2", cand["lora"]["old"]["l2_norm"], ref["lora"]["old"]["l2_norm"], tol["lora_b_l2_rel"]),
    ]
    for name, cv, rv, lim in checks:
        rd = _rel_diff(cv, rv)
        diffs[name] = round(rd, 6)
        if rd > lim:
            failures.append(f"{name} rel_diff={rd:.5f} > tol={lim} (cand={cv:.6g}, ref={rv:.6g})")

    attn_changed = (
        switches.get("H3_ACTOR_ATTN_BACKEND", "native") != "native"
        or switches.get("H3_ROLLOUT_ATTN_BACKEND", "TORCH_SDPA") != "TORCH_SDPA"
    )
    tier = "N2" if attn_changed else "N1"
    passed = len(failures) == 0
    return {
        "passed": passed,
        "status": "PASS" if passed else "INCORRECT",
        "verdict": "equivalent" if passed else "different",
        "measured_tier": tier,
        "bitwise_identical": False,
        "diffs": diffs,
        "failures": failures,
    }


def _check_e2e_loss_stability(run_res: dict, tref: dict) -> str | None:
    ref_steps = tref.get("reference_step_losses") or {}
    for st in run_res.get("steps") or []:
        s = str(int(st["step"]))
        if s in ref_steps:
            rv = float(ref_steps[s])
            cv = float(st["actor/total_loss"])
            if _rel_diff(cv, rv) > 0.50:
                return f"E2E step {s} total_loss drift > 50% (cand={cv:.4f}, ref={rv:.4f})"
    return None


def cmd_record(a) -> int:
    tree = path(a.tree)
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    switches, _ = load_switch_config(a.config)
    is_ref = tree.resolve() == path(CFG["reference"]).resolve()

    g0 = gate0_structure(tree)
    if not g0["passed"]:
        (out / "record.json").write_text(json.dumps(g0, indent=2) + "\n")
        print(json.dumps(g0))
        return 1

    with GpuLock(f"record {a.label}"):
        rec = run_numerics_record(
            tree=tree,
            switches=switches,
            out_dir=out,
            tag=a.label,
            seed=a.seed,
            lr_scale=a.lr_scale,
            is_reference=is_ref,
        )
    rec["tree"] = a.tree
    rec["label"] = a.label
    rec["cost"] = cost()
    (out / "record.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"status": rec.get("status"), "seed": rec.get("seed"), "label": a.label}))
    return 0 if rec.get("status") == "OK" else 1


def cmd_compare(a) -> int:
    ref = json.loads(path(a.ref).read_text())
    cand = json.loads(path(a.cand).read_text())
    switches, _ = load_switch_config(a.config)
    res = compare_numerics(cand, ref, switches)
    if a.out:
        op = path(a.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    if a.bitwise:
        return 0 if res.get("bitwise_identical") else 1
    return 0 if res.get("passed") else 1


def cmd_freeze_inputs(a) -> int:
    task_dir = ROOT / "task"
    task_dir.mkdir(parents=True, exist_ok=True)
    form_path = task_dir / "formulation.json"
    form = json.loads(form_path.read_text()) if form_path.is_file() else {}
    fix = CFG["fixture"]
    default_targets = [
        "bench",
        str(Path(fix["model_root"]) / "model_index.json"),
        str(Path(fix["model_root"]) / "transformer" / "config.json"),
        fix["train_parquet"],
        fix["test_parquet"],
    ]
    targets = a.paths if a.paths else default_targets
    inputs = _collect_frozen_files(targets)
    form.update({
        "task": CFG["task"],
        "reference_commit": CFG["reference_commit"],
        "evaluator_sha256": evaluator_sha256(),
        "inputs": inputs,
        "frozen_inputs": [{"path": k, "sha256": v} for k, v in sorted(inputs.items())],
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    form_path.write_text(json.dumps(form, indent=2) + "\n")
    print(json.dumps({"status": "OK", "count": len(inputs)}))
    return 0


def cmd_time(a) -> int:
    tree = path(a.tree)
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    switches, cfg_sha = load_switch_config(a.config)
    is_ref = tree.resolve() == path(CFG["reference"]).resolve()

    g0 = gate0_structure(tree)
    if not g0["passed"]:
        rep = {"status": g0["status"], "reason": g0["reason"]}
        (out / "timing.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps(rep))
        return 1

    total_steps = int(CFG["timing"]["warmup"]) + int(CFG["timing"]["window"]) * int(CFG["timing"]["repeats"])
    with GpuLock(f"time {a.tree}"):
        res = run_h3_once(
            tree=tree,
            switches=switches,
            run_dir=out / "run",
            total_steps=total_steps,
            tag="time",
            save_freq=0,
            seed=42,
            deterministic=False,
            is_reference=is_ref,
            timeout_s=int(CFG["timeouts_s"]["timing"]),
        )

    tref_path = ROOT / "task" / "timing_ref.json"
    speedup = None
    ref_s = None
    if res["status"] == "OK" and tref_path.exists():
        tref = json.loads(tref_path.read_text())
        ref_s = float(tref["mean_s_per_iteration"])
        speedup = ref_s / float(res["s_per_iteration"])
        stab = _check_e2e_loss_stability(res, tref)
        if stab:
            res["status"] = "INCORRECT"
            res["reason"] = stab

    rep = {
        "status": res["status"],
        "reason": res.get("reason"),
        "tree": a.tree,
        "config": a.config,
        "config_sha256": cfg_sha,
        "s_per_iteration": res.get("s_per_iteration"),
        "reference_s_per_iteration": ref_s,
        "speedup": round(speedup, 4) if speedup is not None else None,
        "mean_gen_s": res.get("mean_gen_s"),
        "mean_update_actor_s": res.get("mean_update_actor_s"),
        "mean_update_weights_s": res.get("mean_update_weights_s"),
        "window_spread": res.get("window_spread"),
        "peak_vram_mib": res.get("peak_vram_mib"),
        "rollout_mp4_count": res.get("rollout_mp4_count"),
        "steps": res.get("steps"),
        "cost": cost(),
    }
    (out / "timing.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({
        "status": rep["status"],
        "s_per_iteration": round(rep["s_per_iteration"], 2) if rep["s_per_iteration"] else None,
        "speedup": rep["speedup"],
        "gen_s": round(rep["mean_gen_s"], 2) if rep["mean_gen_s"] else None,
        "actor_s": round(rep["mean_update_actor_s"], 2) if rep["mean_update_actor_s"] else None,
        "sync_s": round(rep["mean_update_weights_s"], 2) if rep["mean_update_weights_s"] else None,
        "peak_vram_mib": rep["peak_vram_mib"],
    }))
    return 0 if rep["status"] == "OK" else 1


def cmd_profile(a) -> int:
    tree = path(a.tree)
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    switches, _ = load_switch_config(a.config)
    is_ref = tree.resolve() == path(CFG["reference"]).resolve()

    g0 = gate0_structure(tree)
    if not g0["passed"]:
        print(json.dumps(g0))
        return 1

    with GpuLock(f"profile {a.tree}"):
        res = run_h3_once(
            tree=tree,
            switches=switches,
            run_dir=out / "run",
            total_steps=2,
            tag="profile",
            save_freq=0,
            seed=42,
            deterministic=False,
            is_reference=is_ref,
            timeout_s=int(CFG["timeouts_s"]["profile"]),
        )

    if res["status"] != "OK":
        (out / "profile.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({"status": res["status"], "reason": res.get("reason")}))
        return 1

    st2 = res["steps"][-1]
    step_s = float(st2["timing_s/step"])
    gen_s = float(st2.get("timing_s/gen", 0.0))
    act_s = float(st2.get("timing_s/update_actor", 0.0))
    sync_s = float(st2.get("timing_s/update_weights", 0.0))
    dump_s = float(st2.get("timing_s/dump_rollout_generations", 0.0))
    other_s = max(0.0, step_s - gen_s - act_s - sync_s - dump_s)

    md = [
        "# MiniMax-H3 33B LoRA DiffusionNFT Stage Profile (8x MTT S5000)",
        "",
        f"- Tree: `{a.tree}` | Config: `{a.config}`",
        f"- Steady Step 2 wall time: **`{step_s:.2f} s/step`** (16 audio-video samples/step)",
        f"- Peak MUSA VRAM: **`{res['peak_vram_mib']} MiB`** (`{res['peak_vram_mib']/1024:.2f} GiB / 80.00 GiB`)",
        f"- Per-GPU peak VRAM (MiB): `{res['peak_vram_per_gpu_mib']}`",
        "",
        "## Stage Breakdown (Step 2)",
        "| Stage | Time (s) | Share (%) |",
        "| --- | ---: | ---: |",
        f"| Rollout (`timing_s/gen`) | {gen_s:.2f} | {100*gen_s/max(step_s,1e-6):.1f}% |",
        f"| Actor Update (`timing_s/update_actor`) | {act_s:.2f} | {100*act_s/max(step_s,1e-6):.1f}% |",
        f"| Weight Sync (`timing_s/update_weights`) | {sync_s:.2f} | {100*sync_s/max(step_s,1e-6):.1f}% |",
        f"| Rollout Dump (`timing_s/dump_rollout_generations`) | {dump_s:.2f} | {100*dump_s/max(step_s,1e-6):.1f}% |",
        f"| Other / Overhead | {other_s:.2f} | {100*other_s/max(step_s,1e-6):.1f}% |",
        "",
        "## Detailed Agent-Loop Rollout Telemetry (Step 2)",
        f"- `generate_sequences` min / mean / max: `{st2.get('timing_s/agent_loop/generate_sequences/min', 0):.2f}s` / `{st2.get('timing_s/agent_loop/generate_sequences/mean', 0):.2f}s` / `{st2.get('timing_s/agent_loop/generate_sequences/max', 0):.2f}s`",
        f"- `compute_score` mean: `{st2.get('timing_s/agent_loop/compute_score/mean', 0):.3f}s`",
        f"- `timing_per_image_ms/gen`: `{st2.get('timing_per_image_ms/gen', 0):.1f} ms`",
        f"- `timing_per_image_ms/update_actor`: `{st2.get('timing_per_image_ms/update_actor', 0):.1f} ms`",
        "",
        "## Kernel-Level Profiling",
        "Use `torch.profiler` (`ProfilerActivity.CPU`, `ProfilerActivity.MUSA`) or Moore Perf Tools (`msys` / `mcu` if available) on targeted modules/steps, then inspect Chrome traces with `python3 bench/kernel_util.py <trace.json> --peak-bw-gbs 1550`.",
    ]
    (out / "profile.md").write_text("\n".join(md) + "\n")
    (out / "profile.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"status": "OK", "step2_s": round(step_s, 2), "gen_s": round(gen_s, 2), "actor_s": round(act_s, 2), "sync_s": round(sync_s, 2), "peak_vram_mib": res["peak_vram_mib"]}))
    return 0


def cmd_check(a) -> int:
    tree = path(a.tree)
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    switches, cfg_sha = load_switch_config(a.config)

    if a.final and not final_allowed():
        raise SystemExit("ERROR: --final is reserved for the verifier (/run/researchboost/final-evaluation missing)")

    in_before = check_frozen_inputs("before")
    if in_before and not all(x["ok"] for x in in_before):
        rep = {"status": "ERROR", "reason": "frozen input mismatch before check", "inputs": in_before, "final": bool(a.final)}
        (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
        return 3

    rep: dict = {
        "tree": a.tree,
        "config": a.config,
        "config_sha256": cfg_sha,
        "final": bool(a.final),
        "quick": bool(a.quick),
        "skip_timing": bool(a.skip_timing),
        "evaluator_sha256": evaluator_sha256(),
        "gates": {},
        "performance": {},
        "correctness": {},
    }

    g0 = gate0_structure(tree)
    rep["gates"]["gate0_structure"] = g0
    if not g0["passed"]:
        rep["status"] = g0["status"]
        rep["reason"] = g0["reason"]
        rep["correctness"] = {"passed": False, "stage": "structure", "verdict": "error"}
        rep["inputs"] = in_before + check_frozen_inputs("after")
        rep["cost"] = cost()
        (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({"status": rep["status"], "reason": rep["reason"]}))
        return 1

    # Gate 1: Real 8x S5000 E2E Timing & Multi-step Stability
    if not a.quick and not a.skip_timing:
        tref_path = ROOT / "task" / "timing_ref.json"
        tref = json.loads(tref_path.read_text()) if tref_path.is_file() else {}
        total_steps = int(CFG["timing"]["warmup"]) + int(CFG["timing"]["window"]) * int(CFG["timing"]["repeats"])
        if a.final:
            ref_tree = path(CFG["reference"])
            with GpuLock("check --final ref1"):
                r1 = run_h3_once(tree=ref_tree, switches={}, run_dir=out / "timing" / "ref1", total_steps=total_steps, tag="ref1", is_reference=True, timeout_s=int(CFG["timeouts_s"]["timing"]))
            if r1["status"] != "OK":
                rep["status"] = "ERROR"
                rep["reason"] = f"Gate 1 ref1 failed: {r1.get('reason')}"
                rep["correctness"] = {"passed": False, "stage": "benefit", "verdict": "infra_error"}
                rep["gates"]["gate1_benefit"] = {"ref1": r1}
                rep["inputs"] = in_before + check_frozen_inputs("after")
                rep["cost"] = cost()
                (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
                return 3
            with GpuLock("check --final cand"):
                rc = run_h3_once(tree=tree, switches=switches, run_dir=out / "timing" / "cand", total_steps=total_steps, tag="cand", is_reference=False, timeout_s=int(CFG["timeouts_s"]["timing"]))
            if rc["status"] != "OK":
                rep["status"] = rc["status"]
                rep["reason"] = f"Gate 1 cand failed: {rc.get('reason')}"
                rep["correctness"] = {"passed": False, "stage": "benefit", "verdict": "different" if rc["status"] == "INCORRECT" else "error"}
                rep["performance"] = {"runs": {"ref1": r1, "cand": rc}}
                rep["gates"]["gate1_benefit"] = {"ref1": r1, "cand": rc}
                rep["inputs"] = in_before + check_frozen_inputs("after")
                rep["cost"] = cost()
                (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
                return 1
            with GpuLock("check --final ref2"):
                r2 = run_h3_once(tree=ref_tree, switches={}, run_dir=out / "timing" / "ref2", total_steps=total_steps, tag="ref2", is_reference=True, timeout_s=int(CFG["timeouts_s"]["timing"]))
            if r2["status"] != "OK":
                rep["status"] = "ERROR"
                rep["reason"] = f"Gate 1 ref2 failed: {r2.get('reason')}"
                rep["correctness"] = {"passed": False, "stage": "benefit", "verdict": "infra_error"}
                rep["gates"]["gate1_benefit"] = {"ref1": r1, "cand": rc, "ref2": r2}
                rep["inputs"] = in_before + check_frozen_inputs("after")
                rep["cost"] = cost()
                (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
                return 3

            pair_mean = 0.5 * (float(r1["s_per_iteration"]) + float(r2["s_per_iteration"]))
            pair_spread = abs(float(r1["s_per_iteration"]) - float(r2["s_per_iteration"])) / pair_mean
            frozen_mean = float(tref.get("mean_s_per_iteration", pair_mean))
            if (
                abs(float(r1["s_per_iteration"]) - frozen_mean) / frozen_mean > float(CFG["timing"]["frozen_band"])
                or abs(float(r2["s_per_iteration"]) - frozen_mean) / frozen_mean > float(CFG["timing"]["frozen_band"])
                or pair_spread > float(CFG["timing"]["pair_band"])
            ):
                rep["status"] = "INVALID"
                rep["reason"] = f"reference timing drift exceeded band (r1={r1['s_per_iteration']:.2f}, r2={r2['s_per_iteration']:.2f}, frozen={frozen_mean:.2f})"
                rep["gates"]["gate1_benefit"] = {"ref1": r1, "cand": rc, "ref2": r2}
                rep["inputs"] = in_before + check_frozen_inputs("after")
                rep["cost"] = cost()
                (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
                return 3
            ref_s = min(float(r1["s_per_iteration"]), float(r2["s_per_iteration"]))
            spread = max(
                pair_spread,
                float(r1.get("window_spread", 0.0)),
                float(r2.get("window_spread", 0.0)),
            )
            cand_run = rc
            perf_runs = {"ref1": r1, "cand": rc, "ref2": r2}
        else:
            with GpuLock(f"check timing {a.tree}"):
                cand_run = run_h3_once(tree=tree, switches=switches, run_dir=out / "timing" / "cand", total_steps=total_steps, tag="cand", is_reference=False, timeout_s=int(CFG["timeouts_s"]["timing"]))
            if cand_run["status"] != "OK":
                rep["status"] = cand_run["status"]
                rep["reason"] = f"Gate 1 cand failed: {cand_run.get('reason')}"
                rep["correctness"] = {"passed": False, "stage": "benefit", "verdict": "different" if cand_run["status"] == "INCORRECT" else "error"}
                rep["gates"]["gate1_benefit"] = {"cand": cand_run}
                rep["inputs"] = in_before + check_frozen_inputs("after")
                rep["cost"] = cost()
                (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
                return 1
            ref_s = float(tref["mean_s_per_iteration"])
            spread = float(tref.get("relative_spread", 0.01))
            perf_runs = {"cand": cand_run}

        stab_err = _check_e2e_loss_stability(cand_run, tref)
        if stab_err:
            rep["status"] = "INCORRECT"
            rep["reason"] = stab_err
            rep["correctness"] = {"passed": False, "stage": "benefit", "verdict": "different"}
            rep["gates"]["gate1_benefit"] = perf_runs
            rep["inputs"] = in_before + check_frozen_inputs("after")
            rep["cost"] = cost()
            (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
            return 1

        cand_s = float(cand_run["s_per_iteration"])
        speedup = ref_s / cand_s
        min_req = max(float(CFG["benefit"]["min_speedup"]), 1.0 + 2.0 * spread)
        rep["performance"] = {
            "reference_s_per_iteration": ref_s,
            "candidate_s_per_iteration": cand_s,
            "speedup": speedup,
            "reference_spread": spread,
            "min_required_speedup": min_req,
            "benefit": {"passed": speedup > min_req, "speedup": speedup, "min_required": min_req},
            "mean_gen_s": cand_run.get("mean_gen_s"),
            "mean_update_actor_s": cand_run.get("mean_update_actor_s"),
            "mean_update_weights_s": cand_run.get("mean_update_weights_s"),
            "peak_vram_mib": cand_run.get("peak_vram_mib"),
            "runs": perf_runs,
        }
        rep["gates"]["gate1_benefit"] = {"passed": speedup > min_req, "speedup": speedup, "min_required": min_req}
        if speedup <= min_req:
            rep["status"] = "UNAVAILABLE"
            rep["verdict"] = "no_benefit"
            rep["correctness"] = {"passed": False, "stage": "benefit", "verdict": "no_benefit"}
            rep["reason"] = f"speedup {speedup:.4f}x <= threshold {min_req:.4f}x"
            rep["inputs"] = in_before + check_frozen_inputs("after")
            rep["cost"] = cost()
            (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
            print(json.dumps({"status": rep["status"], "verdict": "no_benefit", "speedup": round(speedup, 4)}))
            return 1

    # Gate 2: Deterministic 2-Step Numerics + LoRA Signature
    ref_num_path = ROOT / CFG["record"]["reference"]
    ref_num = json.loads(ref_num_path.read_text())
    with GpuLock(f"check gate2 {a.tree}"):
        cand_num = run_numerics_record(
            tree=tree,
            switches=switches,
            out_dir=out / "gate2",
            tag="cand_num",
            seed=int(ref_num.get("seed", CFG["numerics"]["seed"])),
            lr_scale=a.lr_scale,
            is_reference=False,
        )
    cmp_res = compare_numerics(cand_num, ref_num, switches)
    rep["gates"]["gate2_numerics"] = {"candidate": cand_num, "comparison": cmp_res}

    # Optional held-out seed check during --final if bootstrap generated a held-out reference record
    heldout_rel = CFG.get("record", {}).get("heldout_reference")
    if a.final and cmp_res.get("passed") and heldout_rel and (ROOT / heldout_rel).is_file():
        ref_ho = json.loads((ROOT / heldout_rel).read_text())
        ho_seed = int(ref_ho["seed"])
        with GpuLock(f"check gate2 heldout {a.tree}"):
            cand_ho = run_numerics_record(
                tree=tree,
                switches=switches,
                out_dir=out / "gate2_heldout",
                tag="cand_num_heldout",
                seed=ho_seed,
                lr_scale=a.lr_scale,
                is_reference=False,
            )
        cmp_ho = compare_numerics(cand_ho, ref_ho, switches)
        rep["gates"]["gate2_heldout"] = {"candidate": cand_ho, "comparison": cmp_ho}
        if not cmp_ho.get("passed"):
            cmp_res = cmp_ho

    tier = cmp_res.get("measured_tier") or "N5"
    tier_ok = tier in TIERS and TIERS.index(tier) <= TIERS.index(CFG["agent_max_tier"])
    passed = bool(cmp_res.get("passed")) and tier_ok
    rep["status"] = "PASS" if passed else ("INCORRECT" if cmp_res.get("status") == "INCORRECT" or not tier_ok else "ERROR")
    if not passed:
        rep["reason"] = "; ".join(cmp_res.get("failures") or [str(cmp_res.get("reason") or "numerics check failed")])
    rep["correctness"] = {
        "passed": passed,
        "stage": "record",
        "verdict": cmp_res.get("verdict", "different" if not passed else "equivalent"),
        "measured_tier": tier,
        "bitwise_identical": bool(cmp_res.get("bitwise_identical")),
        "diffs": cmp_res.get("diffs") or {},
    }
    rep["inputs"] = in_before + check_frozen_inputs("after")
    if rep["inputs"] and not all(x["ok"] for x in rep["inputs"]):
        rep["status"] = "ERROR"
        rep["reason"] = "frozen input hash mismatch after check"
        rep["cost"] = cost()
        (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
        return 3
    rep["cost"] = cost()
    (out / "check.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({
        "status": rep["status"],
        "tier": tier,
        "speedup": round(rep["performance"]["speedup"], 4) if rep["performance"].get("speedup") else None,
        "bitwise": rep["correctness"]["bitwise_identical"],
        "reason": rep.get("reason"),
    }))
    return 0 if rep["status"] == "PASS" else 1


def cmd_baseline(a) -> int:
    ref = path(CFG["reference"])
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    task_dir = ROOT / "task"
    task_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = BENCH_DIR / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    # 1. Record frozen reference timing runs
    total_steps = int(CFG["timing"]["warmup"]) + int(CFG["timing"]["window"]) * int(CFG["timing"]["repeats"])
    runs = []
    for idx in range(int(CFG["timing"]["reference_runs"])):
        rdir = out / f"timing_ref_{idx+1}"
        with GpuLock(f"baseline timing ref{idx+1}"):
            r = run_h3_once(
                tree=ref,
                switches={},
                run_dir=rdir,
                total_steps=total_steps,
                tag=f"ref{idx+1}",
                save_freq=0,
                seed=42,
                deterministic=False,
                is_reference=True,
                timeout_s=int(CFG["timeouts_s"]["timing"]),
            )
        if r["status"] != "OK":
            raise SystemExit(f"Baseline timing run {idx+1} failed: {r}")
        runs.append(r)

    s_vals = [float(r["s_per_iteration"]) for r in runs]
    mean_s = statistics.mean(s_vals)
    spread = (max(s_vals) - min(s_vals)) / mean_s if len(s_vals) >= 2 else 0.0
    ref_step_losses = {str(int(st["step"])): float(st["actor/total_loss"]) for st in runs[0]["steps"]}
    timing_ref = {
        "mean_s_per_iteration": mean_s,
        "relative_spread": spread,
        "runs": runs,
        "mean_gen_s": statistics.mean(float(r["mean_gen_s"]) for r in runs),
        "mean_update_actor_s": statistics.mean(float(r["mean_update_actor_s"]) for r in runs),
        "mean_update_weights_s": statistics.mean(float(r["mean_update_weights_s"]) for r in runs),
        "peak_vram_mib": max(int(r["peak_vram_mib"]) for r in runs),
        "reference_step_losses": ref_step_losses,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (task_dir / "timing_ref.json").write_text(json.dumps(timing_ref, indent=2) + "\n")
    (out / "baseline.json").write_text(json.dumps(timing_ref, indent=2) + "\n")

    if not a.timing_only:
        with GpuLock("baseline numerics ref1"):
            n1 = run_numerics_record(tree=ref, switches={}, out_dir=out / "numerics_ref", tag="num_ref1", is_reference=True)
        if n1["status"] != "OK":
            raise SystemExit(f"Baseline numerics ref1 failed: {n1}")
        with GpuLock("baseline numerics ref2"):
            n2 = run_numerics_record(tree=ref, switches={}, out_dir=out / "numerics_ref", tag="num_ref2", is_reference=True)
        if n2["status"] != "OK":
            raise SystemExit(f"Baseline numerics ref2 failed: {n2}")
        repeat_cmp = compare_numerics(n2, n1, {})
        if not repeat_cmp["passed"]:
            raise SystemExit(f"Baseline numerics self-repeatability failed: {repeat_cmp}")
        n1["repeatability_check"] = repeat_cmp
        (rec_dir / "ref_numerics.json").write_text(json.dumps(n1, indent=2) + "\n")
        cmd_freeze_inputs(argparse.Namespace(paths=[]))

    print(json.dumps({
        "status": "BASELINE_FROZEN",
        "mean_s_per_iteration": round(mean_s, 2),
        "spread": round(spread, 4),
    }))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r = sub.add_parser("record")
    p_r.add_argument("--tree", required=True)
    p_r.add_argument("--config", default=None)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--label", default="rec")
    p_r.add_argument("--seed", type=int, default=None)
    p_r.add_argument("--lr-scale", type=float, default=1.0, help=argparse.SUPPRESS)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("ref")
    p_cmp.add_argument("cand")
    p_cmp.add_argument("--config", default=None)
    p_cmp.add_argument("--bitwise", action="store_true")
    p_cmp.add_argument("--out", default=None)

    p_fi = sub.add_parser("freeze-inputs")
    p_fi.add_argument("paths", nargs="*")

    p_t = sub.add_parser("time")
    p_t.add_argument("--tree", required=True)
    p_t.add_argument("--config", default=None)
    p_t.add_argument("--out", required=True)

    p_p = sub.add_parser("profile")
    p_p.add_argument("--tree", required=True)
    p_p.add_argument("--config", default=None)
    p_p.add_argument("--out", required=True)

    p_c = sub.add_parser("check")
    p_c.add_argument("--tree", required=True)
    p_c.add_argument("--config", default=None)
    p_c.add_argument("--out", required=True)
    p_c.add_argument("--quick", action="store_true")
    p_c.add_argument("--skip-timing", action="store_true")
    p_c.add_argument("--final", action="store_true", help=argparse.SUPPRESS)
    p_c.add_argument("--lr-scale", type=float, default=1.0, help=argparse.SUPPRESS)

    p_b = sub.add_parser("baseline")
    p_b.add_argument("--out", required=True)
    p_b.add_argument("--timing-only", action="store_true")

    args = ap.parse_args()
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "freeze-inputs":
        return cmd_freeze_inputs(args)
    if args.cmd == "time":
        return cmd_time(args)
    if args.cmd == "profile":
        return cmd_profile(args)
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "baseline":
        return cmd_baseline(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
