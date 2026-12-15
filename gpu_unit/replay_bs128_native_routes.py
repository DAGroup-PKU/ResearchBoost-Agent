"""Audit four native full-batch captures on the CPU in the archived engine environment."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from decode_manifest import diagnose, launch_config


def replay(model, manifest, capture):
    config, _ = launch_config(manifest)
    suffix = "global" if config.dp_size == 2 else "rank0"
    if not (capture / "complete").is_file():
        raise ValueError("Native capture did not finish")
    for step in range(4):
        path = capture / f"router-step{step}-{suffix}.pt"
        report = diagnose(model, manifest, {}, router_capture=path)
        print(json.dumps(dict(step=step, attention_dp=config.dp_size, **report)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("switches", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    replay(args.model, json.loads(args.switches.read_text()), args.capture)
