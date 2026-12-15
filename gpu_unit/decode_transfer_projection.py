"""Measure the direct-transfer SGLang linear backend on rank-local BS8 modules."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch


def measure(call, x, weight, bias, ref, evict):
    from sglang_linear_dispatch import linear_dispatch, operand_layout
    out, branch = linear_dispatch(call, x, weight, emulate=False)
    torch.testing.assert_close(out.cpu().float(), ref, atol=.03, rtol=.03)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = call()
    times = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(15):
        evict.fill_(1)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000)
    torch.testing.assert_close(replayed.cpu().float(), ref, atol=.03, rtol=.03)
    return dict(branch=branch, layout=operand_layout(weight, x, bias), median_us=median(times), samples_us=times)


@torch.inference_mode()
def run(args):
    seed = json.loads((args.seed / "switches.json").read_text())
    os.environ.update(seed["environment"])
    sys.path.insert(0, str(args.seed / "qwen35moe_bs8/sglang/python"))
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, override_platform, publish
    from sglang.srt.server_args import ServerArgs
    from sglang_model_memory import build_qwen_moe, qwen_groups
    groups = qwen_groups(8, 0)
    torch.manual_seed(397)
    with override_platform(is_cuda=True):
        server = ServerArgs(model_path=str(args.model), device="cpu" if args.geometry_only else "cuda",
                            tp_size=8, ep_size=8, page_size=64)
        publish(server, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        config = ModelConfig.from_server_args(server)
        with get_parallel().override(**groups):
            model = build_qwen_moe(config.hf_config, 8, groups=groups)
            layers = model.model.layers
            modules = {
                "gdn_qkvz": layers[0].linear_attn.in_proj_qkvz, "gdn_ba": layers[0].linear_attn.in_proj_ba,
                "gdn_output": layers[0].linear_attn.out_proj, "attention_qkv": layers[3].qkv_proj,
                "attention_output": layers[3].o_proj, "shared_gate_up": layers[0].mlp.shared_expert.gate_up_proj,
                "shared_down": layers[0].mlp.shared_expert.down_proj, "router": layers[0].mlp.gate,
            }
            evict = None if args.geometry_only else torch.empty(96 << 20, dtype=torch.uint8, device="cuda")
            entries = []
            def calibrate(row, call, x, weight, bias, ref):
                def sample():
                    return measure(call, x, weight, bias, ref, evict)
                row.update(sample())
                if row["branch"] == "run_auto_prefetch_v4":
                    with patch.dict(os.environ, {"SGLANG_OPT_SM90_GEMM_PREFETCH_PDL_V4": "0"}):
                        control = sample()
                    if control["branch"] == row["branch"]:
                        raise ValueError("Native prefetch switch did not change the kernel")
                    entries.append(dict(row, **control))
                    from sglang.srt.layers.quantization import unquant
                    with patch.object(unquant, "_enable_hopper_bf16_smallm_gemm", False):
                        entries.append(dict(row, **sample()))

            for name, module in modules.items():
                n, k = module.weight.shape
                row = dict(name=name, m=8, k=k, n=n, module=type(module).__name__, backend=type(module.quant_method).__name__)
                if not args.geometry_only:
                    module.to_empty(device="cuda")
                    module.weight.normal_(std=k**-.5)
                    if module.bias is not None:
                        module.bias.zero_()
                    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
                    ref = torch.nn.functional.linear(x.cpu().float(), module.weight.cpu().float())
                    module.quant_method.process_weights_after_loading(module)
                    calibrate(row, lambda: module.quant_method.apply(module, x, module.bias),
                              x, module.weight, module.bias, ref)
                entries.append(row)

            from sglang.srt.models import qwen3_5
            gdn = layers[0].linear_attn
            with patch.object(qwen3_5, "_is_cuda", True):
                gdn.finalize_fused_in_proj()
            weight = gdn._fused_in_proj_weight
            n, k = weight.shape
            row = dict(name="gdn_packed_input", m=8, k=k, n=n, module=type(gdn).__name__, backend="bf16_gemm_dispatch")
            if not args.geometry_only:
                x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
                # Validate against both original projections on the same input, including output order.
                ref = torch.cat([torch.nn.functional.linear(x.cpu().float(), proj.weight.cpu().float())
                                 for proj in (gdn.in_proj_qkvz, gdn.in_proj_ba)], dim=-1)
                calibrate(row, lambda: qwen3_5.bf16_gemm_dispatch(x, weight, None), x, weight, None, ref)
            entries.append(row)
    return dict(source="a69bb4c54d93d97fb5efeb36e7b694e191c41f60", ranks=8,
                device=None if args.geometry_only else torch.cuda.get_device_name(), entries=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("--geometry-only", action="store_true")
    print(json.dumps(run(parser.parse_args())))
