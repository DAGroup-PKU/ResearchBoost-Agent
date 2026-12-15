"""Run archived decoder graph preparation on meta tensors with a controlled NVLS capability."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from capture_bs8_graph_setup import layer_setup


def replay(directory, rank, nvls, *, probe_boundaries=False):
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers import dp_attention as dp
    from sglang.srt.models import qwen3_5
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, override_platform, publish
    from sglang.srt.server_args import ServerArgs
    from sglang_model_memory import build_qwen_moe, qwen_groups
    with override_platform(is_cuda=True), ExitStack() as stack:
        args = ServerArgs(model_path=directory, device="cpu", tp_size=8, ep_size=8, page_size=64,
                          mamba_ssm_dtype="bfloat16", kv_cache_dtype="fp8_e4m3")
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
        cfg = ModelConfig.from_server_args(args)
        groups = qwen_groups(8, rank)
        stack.enter_context(get_parallel().override(**groups))
        dp.initialize_dp_attention(args)
        dp.init_dp_gathered_buffer(cfg)
        stack.enter_context(patch.object(qwen3_5, "_is_cuda", True))
        module = build_qwen_moe(cfg.hf_config, 8, rank, groups=groups).model
        from sglang_graph_prepare import prepare
        prepare(module, stack, nvls=nvls, world_size=8, register_plane=probe_boundaries)
        with torch.device("meta"):
            if probe_boundaries:
                from replay_bs8_boundary import boundary_controls
                return boundary_controls(module, rank)
        return layer_setup(module)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("switches", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nvls", action="store_true")
    parser.add_argument("--probe-boundaries", action="store_true")
    args = parser.parse_args()
    os.environ.update(json.loads(args.switches.read_text())["environment"])
    args.output.write_text(json.dumps([replay(args.model, rank, args.nvls, probe_boundaries=args.probe_boundaries) for rank in range(8)]))
