"""Prepare machine-specific records before the agent starts; never runs during grading.

Runs as root on the 8 allocated MTT S5000 (MP31) GPUs:
  1. Verifies 8 GPUs with >= 75 GiB HBM each and prepares the GPU lock file.
  2. Records the reference twice in deterministic mode (seed=42) and checks repeatability,
     freezing bench/records/ref_numerics.json (or restores from $ASSETS/pack and verifies).
  3. Optionally records a held-out deterministic seed (seed=1337) for final evaluation as
     bench/records/ref_numerics_heldout.json (kept root-only readable via verifier, or frozen).
  4. Freezes input fingerprints into task/formulation.json (all world-readable).
  5. Runs the unchanged tree's quick check (must PASS) and full check --final (must be
     UNAVAILABLE / no_benefit; its two reference timings are written to task/timing_ref.json).
  6. Acceptance controls (RESEARCHBOOST_MINIMAX_H3_CONTROLS=1):
     - lr_scale=1.02 must be rejected as INCORRECT by Gate 2.
     - disabling param_offload must PASS Gate 2 at N0/N1.
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

WS = Path("/opt/researchboost/ws")
ASSETS = Path(os.environ.get("ASSETS", "/opt/researchboost/assets"))
CANDIDATE = "/submission/minimax_h3_diffusion_nft"
PY = sys.executable
SCRATCH = Path("/tmp/minimax-h3-prep")
MIN_GPU_MEMORY_GIB = 75
PACK = ASSETS / "pack"
PACK_FILES = ["bench/records/ref_numerics.json"]
HELDOUT_SEED = 1337


def log(message: str) -> None:
    print("[bootstrap %s] %s" % (datetime.now().strftime("%H:%M:%S"), message), flush=True)


def run(*args: str, cwd: Path = WS, env: dict[str, str] | None = None) -> None:
    log("run: %s" % " ".join(str(a) for a in args))
    subprocess.run([PY, *args], cwd=cwd, check=True, env=env)


def check_gpus(config: dict) -> list[str]:
    import torch

    world = int(config["world_size"])
    if hasattr(torch, "musa") and torch.musa.is_available():
        backend = torch.musa
    elif torch.cuda.is_available():
        backend = torch.cuda
    else:
        raise RuntimeError("No MUSA/GPU devices available for bootstrap")
    count = backend.device_count()
    if count != world:
        raise RuntimeError(f"This task requires exactly {world} allocated GPU(s), found {count}")
    props = [backend.get_device_properties(i) for i in range(count)]
    small = [p.name for p in props if p.total_memory / (2 ** 30) < MIN_GPU_MEMORY_GIB]
    if small:
        raise RuntimeError(f"This task requires at least {MIN_GPU_MEMORY_GIB} GiB per GPU, found {small}")
    return [p.name for p in props]


def check_arm(tree: str, output: str, expected_status: str, *options: str, config_path: str | None = None) -> dict:
    opts = list(options)
    if "--quick" not in opts and "--skip-timing" not in opts:
        opts.append("--final")
    cmd = [PY, "bench/bench.py", "check", "--tree", tree, "--out", output, *opts]
    if config_path:
        cmd.extend(["--config", config_path])
    log("check %s -> %s %s (expect %s)" % (tree, output, " ".join(opts), expected_status))
    res = subprocess.run(cmd, cwd=WS)
    data = json.loads((WS / output / "check.json").read_text())
    got = data.get("status")
    want_rc = 0 if expected_status == "PASS" else 1
    if got != expected_status or res.returncode != want_rc:
        raise RuntimeError(
            f"Preparation control failed ({output}): got status={got} rc={res.returncode}, "
            f"expected status={expected_status} rc={want_rc}; reason={data.get('reason')}"
        )
    log("check %s: %s (tier=%s)" % (output, got, (data.get("correctness") or {}).get("measured_tier")))
    return data


def write_ready(devices: list[str], mode: str, started: float, **extra) -> None:
    payload = dict(
        status="ready",
        mode=mode,
        gpus=devices,
        world_size=len(devices),
        preparation={"mode": mode, "seconds": round(time.time() - started)},
        created=datetime.now().isoformat(timespec="seconds"),
        **extra,
    )
    (WS / "task/ready.json").write_text(json.dumps(payload, indent=1) + "\n")
    log("ready (%s preparation, %.1f min)" % (mode, (time.time() - started) / 60.0))


def main() -> None:
    started = time.time()
    config = json.loads((WS / "bench/bench.json").read_text())
    devices = check_gpus(config)
    log("GPUs: %s" % devices)

    lock = Path(config["gpu_lock"])
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch()
    lock.chmod(0o666)

    smoke = os.environ.get("RESEARCHBOOST_SMOKE") == "1"
    controls = os.environ.get("RESEARCHBOOST_MINIMAX_H3_CONTROLS", "1") == "1"
    pack = (PACK / "pack.json").is_file() and not smoke
    if pack and json.loads((PACK / "pack.json").read_text()).get("world_size", 8) != int(config["world_size"]):
        log("preparation pack world_size mismatch: running full preparation")
        pack = False

    for d in ("task", "bench/records"):
        (WS / d).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    ref_tree = config["reference"]
    ref_record_dst = WS / config["record"]["reference"]
    if pack:
        for rel in PACK_FILES:
            shutil.copyfile(PACK / rel, WS / rel)
        run("bench/bench.py", "record", "--tree", ref_tree, "--out", "runs/bootstrap/record_a", "--label", "ref_a")
        same = subprocess.run(
            [PY, "bench/bench.py", "compare", config["record"]["reference"], "runs/bootstrap/record_a/record.json"],
            cwd=WS,
            stdout=subprocess.DEVNULL,
        )
        if same.returncode != 0:
            log("reference record differs from preparation pack: falling back to full preparation")
            ref_record_dst.unlink(missing_ok=True)
            pack = False
        else:
            log("reference record verified against preparation pack")

    if not pack:
        run("bench/bench.py", "record", "--tree", ref_tree, "--out", "runs/bootstrap/record_a", "--label", "ref_a")
        run("bench/bench.py", "record", "--tree", ref_tree, "--out", "runs/bootstrap/record_b", "--label", "ref_b")
        run("bench/bench.py", "compare", "runs/bootstrap/record_a/record.json", "runs/bootstrap/record_b/record.json")
        shutil.copyfile(WS / "runs/bootstrap/record_a/record.json", ref_record_dst)
        if not smoke and config["record"].get("heldout_reference"):
            run(
                "bench/bench.py",
                "record",
                "--tree",
                ref_tree,
                "--out",
                "runs/bootstrap/record_heldout",
                "--label",
                "ref_heldout",
                "--seed",
                str(HELDOUT_SEED),
            )
            ho_dst = Path(config["record"]["heldout_reference"])
            if not ho_dst.is_absolute():
                ho_dst = WS / ho_dst
            ho_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WS / "runs/bootstrap/record_heldout/record.json", ho_dst)
            os.chown(ho_dst.parent, 0, 0)
            ho_dst.parent.chmod(0o700)
            os.chown(ho_dst, 0, 0)
            ho_dst.chmod(0o600)

    run("bench/bench.py", "freeze-inputs")

    # Quick check on unchanged candidate tree
    check_arm(CANDIDATE, "runs/bootstrap/quick", "PASS", "--quick")
    if smoke:
        shutil.rmtree(SCRATCH, ignore_errors=True)
        write_ready(devices, "smoke", started)
        return

    if pack:
        run("bench/bench.py", "baseline", "--out", "runs/bootstrap/baseline", "--timing-only")
    else:
        full = check_arm(CANDIDATE, "runs/bootstrap/full", "UNAVAILABLE")
        perf = full.get("performance") or {}
        runs = perf.get("runs") or {}
        r1 = runs.get("ref1") or {}
        r2 = runs.get("ref2") or {}
        ref_s = float(perf["reference_s_per_iteration"])
        ref_step_losses = {str(int(st["step"])): float(st["actor/total_loss"]) for st in (r1.get("steps") or [])}
        timing_ref = {
            "mean_s_per_iteration": ref_s,
            "relative_spread": float(perf.get("reference_spread", 0.0)),
            "runs": [r1, r2],
            "mean_gen_s": 0.5 * (float(r1.get("mean_gen_s", 0.0)) + float(r2.get("mean_gen_s", 0.0))),
            "mean_update_actor_s": 0.5 * (float(r1.get("mean_update_actor_s", 0.0)) + float(r2.get("mean_update_actor_s", 0.0))),
            "mean_update_weights_s": 0.5 * (float(r1.get("mean_update_weights_s", 0.0)) + float(r2.get("mean_update_weights_s", 0.0))),
            "peak_vram_mib": max(int(r1.get("peak_vram_mib", 0)), int(r2.get("peak_vram_mib", 0))),
            "reference_step_losses": ref_step_losses,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (WS / "task/timing_ref.json").write_text(json.dumps(timing_ref, indent=2) + "\n")

    if controls and not pack:
        # Must-reject control: 1.02x learning rate perturbation must be caught by Gate 2.
        check_arm(CANDIDATE, "runs/bootstrap/control_lr_1p02", "INCORRECT", "--skip-timing", "--lr-scale", "1.02")
        # Must-accept control: disabling FSDP parameter offload preserves exact numerics.
        ctrl_cfg = SCRATCH / "control_no_offload.json"
        ctrl_cfg.write_text(json.dumps({"environment": {"H3_PARAM_OFFLOAD": "False"}}, indent=2) + "\n")
        check_arm(CANDIDATE, "runs/bootstrap/control_no_offload", "PASS", "--skip-timing", config_path=str(ctrl_cfg))

    shutil.rmtree(SCRATCH, ignore_errors=True)
    write_ready(devices, "pack" if pack else "full", started, controls=bool(controls and not pack))


if __name__ == "__main__":
    main()
