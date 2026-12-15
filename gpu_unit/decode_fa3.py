"""Synthetic paged FP8 decode on the same FA3 entry used by the archived worker."""
import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from paged_attention import decode


def check(rows, heads, length, verify=False, page=64, decode_steps=None, lengths=None):
    dim = 256
    blocks = (length + page - 1) // page
    def fp8(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    q = fp8((rows, heads, dim))

    if lengths is None:
        lengths = [length - i % min(length, 41) for i in range(rows)]
    if len(lengths) != rows or min(lengths) < 1 or max(lengths) != length:
        raise ValueError("Invalid rank-local decode lengths")
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    geometry = None
    if decode_steps is None:
        table = torch.randperm(blocks*rows, device="cuda", dtype=torch.int32).reshape(rows, blocks)
        count = blocks*rows
    else:
        from decode_page_table import allocated_pages, page_geometry
        table = allocated_pages(lens.tolist(), page, decode_steps)
        geometry = page_geometry(table, lens.tolist(), page)
        table = table.cuda()
        count = int(table.max()) + 1
    k = fp8((count, page, 1, dim))
    v = fp8(k.shape)
    cu = torch.arange(rows+1, device="cuda", dtype=torch.int32)
    def call():
        return flash_attn_with_kvcache(q=q, k_cache=k, v_cache=v, page_table=table, cache_seqlens=lens,
                                       cu_seqlens_q=cu, max_seqlen_q=1, softmax_scale=dim**-0.5,
                                       causal=True, ver=3)
    result = call()
    if verify:
        expected = decode(q.cpu(), k.cpu(), v.cpu(), table.cpu(), lens.cpu())
        torch.testing.assert_close(result.float().cpu(), expected, atol=0.012, rtol=0.06)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            call()
    times = []
    for _ in range(11):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e)*1000/8)
    return dict(sequence_lengths=lengths, page_geometry=geometry, page_size=page, decode_steps=decode_steps, rows=rows, q_heads=heads, kv_heads=1, max_length=length,
                median_us=statistics.median(times), samples_us=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocated-pages", type=int, choices=(1,64))
    parser.add_argument("--fixed-workloads", type=Path, help="JSON array of fixed 128-request length vectors")
    args = parser.parse_args()
    page = args.allocated_pages or 64
    steps = 32 if args.allocated_pages else None
    torch.manual_seed(35)
    torch.set_num_threads(2)
    check(8, 4, 137, True, page, steps)
    entries = []
    if args.fixed_workloads:
        cases = {}
        for lengths in json.loads(args.fixed_workloads.read_text()):
            if len(lengths) != 128:
                raise ValueError("Expected 128 requests")
            for rows, heads in ((128, 2), (64, 4)):
                for start in range(0, len(lengths), rows):
                    chunk = tuple(lengths[start:start+rows])
                    cases[heads, chunk] = None
        for heads, chunk in cases:
            entries.append(check(len(chunk), heads, max(chunk), page=page, decode_steps=steps, lengths=chunk))
    else:
        for b,h in ((128,2),(64,4)):
            for n in (4096,8192,9216):
                entries.append(check(b,h,n,page=page,decode_steps=steps))
    print(json.dumps(dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                          capability=torch.cuda.get_device_capability(), entries=entries)))
