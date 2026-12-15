"""Check the transferred split-KV decode and fused output gate against CPU numerics."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import torch


def measure_store(table, lengths, key, value):
    from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate as rope
    from fp8_store_dispatch import instrument_store
    n = len(lengths)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    packed = torch.randn(n, 2560, **opts)
    qg, k, v = packed.split((2048, 256, 256), dim=-1)
    qw, kw = torch.randn(2, 256, **opts) * .125
    offsets = torch.tensor(lengths, dtype=torch.long) - 1
    loc = (64*table[torch.arange(n), offsets//64].long() + offsets%64).cuda()
    pos = offsets.cuda()
    angles = torch.randn(max(lengths), 32, device="cuda")
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    kb, vb = key.view(-1, 1, 256), value.view(-1, 1, 256)
    def call():
        return rope.fused_qk_gemma_rmsnorm_rope_gate_fp8_kv(
            qg, k, v, kb, vb, loc, qw, kw, cache, pos, 1e-6, 4, 1, 256, 64)
    observed = []
    with instrument_store(rope, lambda variant, geometry, loc: observed.append((variant, geometry, loc.tolist())),
                          emulate=False):
        call()
    (variant, geometry, locations), = observed
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qo, go = call()
    times = []
    for _ in range(15):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000)
    q, gate = qg.cpu().reshape(n, 4, 512).chunk(2, dim=-1)
    cs, sn = cache.cpu()[offsets].unsqueeze(1).chunk(2, dim=-1)
    def expected(x, w):
        x = torch.nn.functional.rms_norm(x.float(), (256,), eps=1e-6) * (1 + w.cpu().float())
        x = x.bfloat16().float()
        a, b = x[..., :32], x[..., 32:64]
        return torch.cat((a*cs-b*sn, b*cs+a*sn, x[..., 64:]), dim=-1).bfloat16().to(torch.float8_e4m3fn).float()
    keys = kb.view(torch.uint8).index_select(0, loc).view(torch.float8_e4m3fn)
    vals = vb.view(torch.uint8).index_select(0, loc).view(torch.float8_e4m3fn)
    for actual, ref in ((qo.cpu().float().view_as(q), expected(q, qw)),
                        (keys.cpu().float(), expected(k.cpu().view(n,1,256), kw))):
        if ((actual-ref).norm() / ref.norm()).item() > .01:
            raise ValueError("Fused FP8 Q/K output differs from RMSNorm and RoPE reference")
    torch.testing.assert_close(go.cpu(), gate, rtol=0, atol=0)
    torch.testing.assert_close(vals.cpu().float().flatten(1), v.cpu().to(torch.float8_e4m3fn).float(), rtol=0, atol=0)
    return dict(variant=variant, geometry=geometry, locations=locations, median_us=median(times), samples_us=times)


@torch.inference_mode()
def run(seed, lengths):
    os.environ.update(json.loads((seed / "switches.json").read_text())["environment"])
    sys.path.insert(0, str(seed / "qwen35moe_bs8/sglang/python"))
    from sglang.kernels.ops.attention import hopper_fp8_gqa4_d256_decode as split_kv
    from unittest.mock import patch
    from decode_page_table import allocated_pages, page_geometry
    from paged_attention import decode
    table = allocated_pages(lengths, 64, 32)
    def fp8(shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    q = fp8((len(lengths), 4, 256))
    k = fp8((int(table.max())+1, 64, 1, 256))
    v = fp8(k.shape)
    gate = torch.randn(len(lengths), 1024, dtype=torch.bfloat16, device="cuda")
    scale = 256**-.5
    lens = torch.tensor(lengths, dtype=torch.int32)
    expected = decode(q.cpu(), k.cpu(), v.cpu(), table, lens, scale).flatten(1) * gate.cpu().float().sigmoid()
    gpu_table, gpu_lens = table.cuda(), lens.cuda()
    def call():
        return split_kv.hopper_fp8_gqa4_d256_decode_gated(q, k, v, gpu_table, gpu_lens, gate, scale)
    module = split_kv._jit_hopper_fp8_gqa4_d256_decode_module()
    selected = []
    class RecordVariant:
        def __getattr__(self, name):
            selected.append(name)
            return getattr(module, name)
    with patch.object(split_kv, "_jit_hopper_fp8_gqa4_d256_decode_module", return_value=RecordVariant()):
        call()
    variant, = selected
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    times = []
    evict = torch.empty(96<<20, device="cuda", dtype=torch.uint8)
    for _ in range(15):
        evict.fill_(1)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000)
    actual = out.cpu().float()
    torch.testing.assert_close(actual, expected, atol=.012, rtol=.06)
    store = measure_store(table, lengths, k, v)
    with patch.dict(os.environ, {"SGLANG_OPT_SM90_FP8_QKV_CUDA_PDL": "0"}):
        fallback_store = measure_store(table, lengths, k, v)
    if store["variant"] != "cuda_pdl" or fallback_store["variant"] != "triton_pdl":
        raise ValueError("Native store controls selected unexpected implementations")
    return dict(fp8_qkv_store=store, fallback_store=fallback_store, variant=variant, sequence_lengths=lengths, page_geometry=page_geometry(table, lengths, 64),
                max_abs_error=float((actual-expected).abs().max()), median_us=median(times), samples_us=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=Path)
    parser.add_argument("--capture", type=Path, help="Four original TP8 decode-step router observations")
    args = parser.parse_args()
    torch.manual_seed(397)
    torch.set_num_threads(1)
    workloads = [[8192-i for i in range(8)], [8192]*8, [4096-i for i in range(8)], [9216-i for i in range(8)]]
    if args.capture:
        workloads = []
        for step in range(4):
            observed = torch.load(args.capture / f"router-step{step}-rank0.pt",
                                  weights_only=True, map_location="cpu")["sequence_lengths"]
            if observed.shape != (8,) or observed.dtype not in (torch.int32, torch.int64) or observed.min() <= 32:
                raise ValueError("Invalid captured BS8 context lengths")
            if observed.tolist() not in workloads:
                workloads.append(observed.tolist())
    print(json.dumps(dict(device=torch.cuda.get_device_name(), entries=[run(args.seed, lengths) for lengths in workloads])))
