"""Run one SFT optimizer rank on CPU, then price its operations outside the candidate container."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from bs8_split_replay import ROOT, copy_trace

sys.path.insert(0, str(ROOT / "gpu_unit"))
from price_sft_optimizer import price_trace


def replay(tree, config, rank, expected_elements, data, image):
    if not 0 <= rank < 16 or expected_elements < 1:
        raise ValueError("Invalid SFT rank or shard size")
    digest = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True).strip()
    if not digest.startswith("sha256:") or len(digest) != 71:
        raise ValueError("Expected a pinned local worker image")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        adapter, output = root / "adapter", root / "out"
        adapter.mkdir()
        output.mkdir()
        output.chmod(0o777)
        for module in ("megatron_ddp", "megatron_optimizer_worker", "megatron_training_model",
                       "megatron_attention", "megatron_gdn", "sft_submission", "training_gdn", "training_attention"):
            shutil.copyfile(ROOT / "pkg" / (module + ".py"), adapter / (module + ".py"))
        shutil.copyfile(ROOT / "gpu_unit/replay_sft_optimizer.py", adapter / "collect.py")
        command = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
                   "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--cpus=2", "--memory=8g", "--pids-limit=128", "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=2g",
                   "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1",
                   "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFER_LAW_SUBMISSION_SWITCHES=/switches.json",
                   "-e", "PYTHONPATH=/megatron:/slime:/adapter"]
        for src, dest, access in ((tree / "moe_sft/Megatron-LM", "/megatron", "ro"),
                                  (tree / "moe_sft/slime", "/slime", "ro"),
                                  (tree / "switches.json", "/switches.json", "ro"),
                                  (config, "/model/config.json", "ro"),
                                  (adapter, "/adapter", "ro"), (output, "/out", "rw")):
            command.extend(["-v", f"{src.resolve(strict=True)}:{dest}:{access}"])
        subprocess.run([*command, "--entrypoint", "/bin/sh", digest, "-c",
                        'export LD_LIBRARY_PATH=/usr/local/cuda/compat:$LD_LIBRARY_PATH; exec python3 "$@"',
                        "python3", "/adapter/collect.py", "/model", str(rank),
                        "/megatron/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py",
                        "--output", "/out/events.json"], check=True, stdout=subprocess.DEVNULL)
        safe = root / "events.json"
        copy_trace(output / "events.json", safe)
        record = json.loads(safe.read_text())
    if record["rank"] != rank or record["optimizer_elements"] != expected_elements:
        raise ValueError("Submitted optimizer differs from the expected DDP shard geometry")
    trace = record.pop("optimizer_trace")
    placement = record["optimizer_placement"]
    if placement != dict(fraction=1, gradient_dtype="torch.float32", overlap=True, pin_grad=True, pin_param=True):
        raise ValueError("No matched concurrent optimizer calibration")
    record["optimizer_us"] = price_trace(trace, data, 8, expected_elements)
    record["trace_events"] = len(trace)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "config", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--elements", type=int, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    result = replay(args.tree, args.config, args.rank, args.elements, args.data, args.image)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
