"""Replay one captured pre-adaptation workload through a submitted EP8 forward and loader."""
import argparse
import json
from pathlib import Path

import torch

from trace_bs8_forward import add_trace_options, collect
from price_bs8_forward import add_price_options, price


def replay(args):
    return price(args, collect(args))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "switches", "residency", "capture", "data", "output"):
        parser.add_argument(name, type=Path)
    add_trace_options(parser)
    add_price_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(replay(args)))
