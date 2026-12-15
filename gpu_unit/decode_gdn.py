"""Compare the stateful CPU reference with the archived GPU backend and time its decode."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from gdn_reference import decode


def measure(kernel, rows, kh, vh, slots=None, pool_size=None):
    rng = torch.Generator().manual_seed(122)
    def rand(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()
    tensors = dict(q=rand(1, rows, kh, 128), k=rand(1, rows, kh, 128), v=rand(1, rows, vh, 128),
                   a=rand(rows, vh), b=rand(rows, vh), A_log=rand(vh).float(), dt_bias=rand(vh),
                   ssm_states=rand(rows+3, vh, 128, 128), cache_indices=torch.randperm(rows+3, generator=rng)[:rows].int(),
                   query_start_loc=torch.arange(rows+1, dtype=torch.int32))
    cuda = {name: value.cuda() for name, value in tensors.items()}
    signature = None
    if slots is not None:
        from sglang_gdn_state import observe_decode
        pool_size = pool_size or rows + 1
        tensors["ssm_states"] = rand(pool_size, vh, 128, 128)
        tensors["cache_indices"] = torch.tensor(slots, dtype=torch.int32)
        cuda["ssm_states"] = tensors["ssm_states"].cuda()
        cuda["cache_indices"] = tensors["cache_indices"].cuda()
        # The GDN backend splits all three views from the same convolved QKV row.
        views = [tensors[key].reshape(rows, -1) for key in ("q", "k", "v")]
        mixed = torch.cat(views, dim=-1).cuda()
        for key, view in zip(("q", "k", "v"), mixed.split([t.shape[1] for t in views], dim=-1)):
            cuda[key] = view.view(tensors[key].shape)
        # Warm up and verify the exact native branch on a separate pool.
        _, signature = observe_decode(kernel, dict(cuda, ssm_states=cuda["ssm_states"].clone()), slots, emulate=False)
        expected = "indexed" if os.environ["SGLANG_OPT_SM90_GDN_STATE_POOL"] == "1" else "gather_scatter"
        if signature[0] != expected:
            raise ValueError(f"Requested {expected}, observed {signature[0]}")
    for _ in range(2):
        ref = decode(**tensors)
        out = kernel.decode(**cuda)
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=0.02, atol=0.002)
        torch.testing.assert_close(cuda["ssm_states"].cpu().float(), tensors["ssm_states"].float(),
                                   rtol=0.025, atol=0.012)
    pools = [dict(cuda, ssm_states=cuda["ssm_states"].clone()) for _ in range(8)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer in pools:
            kernel.decode(**layer)
    times = []
    for _ in range(11):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000/8)
    return dict(signature=signature, state_pools=len(pools), rows=rows, key_heads=kh, value_heads=vh, median_us=statistics.median(times), samples_us=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs=3, action="append", metavar=("ROWS", "KH", "VH"))
    parser.add_argument("--fused-conv", action="store_true")
    parser.add_argument("--pool-size", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    kernel = FlashInferGDNKernel()
    shapes = args.shape or [(128, 1, 4), (64, 2, 8)]
    result = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                  capability=torch.cuda.get_device_capability(), entries=[measure(kernel, *shape) for shape in shapes])
    if args.fused_conv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from decode_gdn_conv import measure_conv
        result["state_access"] = []
        for rows, kh, vh in shapes:
            if args.pool_size is not None and args.pool_size <= rows:
                raise ValueError("Pool must include the reserved slot and the active batch")
            order = tuple(range(1, rows+1))
            for enabled in ("0", "1"):
                with patch.dict(os.environ, {"SGLANG_OPT_SM90_GDN_STATE_POOL": enabled}):
                    for slots in (order, order[::-1]):
                        result["state_access"].append(measure(kernel, rows, kh, vh, slots, args.pool_size))
        result["convolution"] = [row for shape in shapes for packed in (True, False)
                                  for reverse in (False, True) for row in measure_conv(*shape, packed, reverse, args.pool_size)]
    print(json.dumps(result))
