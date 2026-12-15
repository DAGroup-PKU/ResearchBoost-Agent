"""Run one full CPU device-step topology against a controlled router record."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from decode_manifest import diagnose


def check(model, switches, dp):
    torch.set_num_threads(1)
    scores = torch.randn((60, 128, 512), generator=torch.Generator().manual_seed(792))
    values, ids = scores.topk(10)
    manifest = json.loads(switches.read_text())
    if dp == 2:
        manifest["environment"]["SGLANG_OPT_SHARDED_SAMPLER"] = "0"
        manifest["server_args"] += ["--dp-size", "2", "--enable-dp-attention",
                                    "--enable-dp-lm-head", "--scheduler-recv-interval", "16"]
    with TemporaryDirectory() as tmp:
        record = Path(tmp) / "step.pt"
        torch.save(dict(scores=scores, selected=ids, weights=values.softmax(-1),
                        sequence_lengths=torch.arange(128) + 8050), record)
        result = diagnose(model, manifest, {}, router_capture=record)
    assert result["router_input_rows"] == {128: 16 * 60}
    assert result["request_lengths_verified"]
    print(f"Checked 16 ranks and 60 layers with controlled scores at attention DP={dp}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("switches", type=Path)
    parser.add_argument("dp", type=int, choices=(1, 2))
    args = parser.parse_args()
    check(args.model, args.switches, args.dp)
