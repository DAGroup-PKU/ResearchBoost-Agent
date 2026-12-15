"""Replay full-stage hybrid optimizer placement on CPU for the native SFT controls."""
import argparse
import json
from pathlib import Path

import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore
from megatron.core import parallel_state

from megatron_ddp import resident_buffers, submitted_hybrid_step, wrap_stage
from megatron_training_model import build_stage
from sft_submission import apply_slime_environment, ddp_settings, dispatch_settings


def placement(config_dir, rank, source, data):
    apply_slime_environment()
    settings = dispatch_settings()
    dist.init_process_group(backend="fake", store=FakeStore(), world_size=16, rank=rank)
    try:
        parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                 expert_model_parallel_size=8, create_gloo_process_groups=False)
        model = build_stage(config_dir, num_sms=settings.moe_flex_dispatcher_num_sms)
        overlap, gather, fp32 = ddp_settings()
        ddp = wrap_stage(model, grad_reduce_in_fp32=fp32, overlap_grad_reduce=overlap, overlap_param_gather=gather)
        update = submitted_hybrid_step(ddp, source, settings, data, workers=8)
        return dict(rank=rank, offload_fraction=settings.optimizer_offload_fraction,
                    layer_numbers=[layer.layer_number for layer in model.decoder.layers],
                    buffers=resident_buffers(ddp), **update)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("rank", type=int)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path, nargs="?", help="Omit to emit raw operations without mounting calibration data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = placement(args.config, args.rank, args.source, args.data)
    if args.output is None:
        print(json.dumps(record))
    else:
        with args.output.open("x") as stream:
            json.dump(record, stream, allow_nan=False)
