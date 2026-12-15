"""Frozen FP8 FA3 grids; --trace prices each observed attention replica separately."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median


LAYOUT = dict(tp=16, dp=1, rows=128, q_heads=2, kv_heads=1, head_dim=256,
              page_size=64, dtype='float8_e4m3fn', backend='flash_attn_with_kvcache/ver3')

LEGACY_PRODUCER_SHA256 = 'be6fc79649f614aadef8f640e63b909602a4006f7f705e1b4b2983dbccd15d50'


def layout(dp):
    if dp not in (1, 2, 4):
        raise ValueError('Unsupported attention mesh')
    return dict(LAYOUT, tp=16//dp, dp=dp, rows=128//dp, q_heads=2*dp)


def decode_orders(trace, lengths):
    """Require one fixed decode order per replica, after potentially uneven prefill."""
    dp = len(trace['replicas'])
    width = layout(dp)['tp']
    if (trace['topology'] != [2, 16, 16, dp] or len(lengths) != 128 or
            list(map(list, trace['attention_mesh'])) != [[i%width,width,i//width,dp] for i in range(16)]):
        raise ValueError('Wrong attention split')
    orders = []
    for owner, plans in enumerate(trace['replicas']):
        if len(plans) <= 127 or any(p['mode'] != 'extend' for p in plans[:-127]):
            raise ValueError('Expected prefill then 127 fixed decode batches')
        ids = [row[0] for row in plans[-127]['rows']]
        if sorted(ids) != list(range(owner,128,dp)) or any(type(i) is not int for i in ids):
            raise ValueError('Wrong replica membership')
        for step, batch in enumerate(plans[-127:], 1):
            if batch['mode'] != 'decode' or [list(row) for row in batch['rows']] != [
                    [i, lengths[i]+step-1, lengths[i]+step] for i in ids]:
                raise ValueError('Decode rows or sequence lengths changed')
        orders.append(ids)
    return orders


def measure(prompts, orders=None):
    import torch
    from decode_fa3 import check
    torch.manual_seed(35)
    torch.set_num_threads(2)
    lengths = [len(r['input_ids']) for r in json.loads(prompts)]
    if len(lengths) != 128 or min(lengths) < 1 or max(lengths) > 8192:
        raise ValueError('Expected synthetic BS128 inputs')
    check(8, 4, 137, verify=True, page=64, decode_steps=32)
    shape = layout(len(orders) if orders else 1)
    entries = []
    for order in orders or [range(128)]:
        for step in range(1, 128):
            current = [lengths[i]+step for i in order]
            entries.append(check(len(order), shape['q_heads'], max(current), page=64,
                                 decode_steps=step, lengths=current))
    return dict(layout=shape, prompts_sha256=sha256(prompts).hexdigest(),
                probe_sha256=sha256(Path(__file__).with_name('decode_fa3.py').read_bytes()).hexdigest(),
                device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), entries=entries)


def series(report, prompts_sha, lengths, geometries, probe_sha, orders):
    dp = len(orders)
    shape = layout(dp)
    if (report['layout'] != shape or report['capability'] != [9, 0] or report['prompts_sha256'] != prompts_sha
            or report['probe_sha256'] != probe_sha or len(report['entries']) != 127*dp or len(lengths) != 128
            or report.get('orders', [list(range(128))]) != orders or len(geometries) != dp):
        raise ValueError('Unmatched FA3 measurement')
    from decode_page_table import allocated_pages, page_geometry
    result = []
    for owner, ids in enumerate(orders):
        if sorted(ids) != list(range(owner,128,dp)):
            raise ValueError('Unmatched FA3 ownership')
        medians = []
        for step in range(1, 128):
            row = report['entries'][127*owner+step-1]
            current = [lengths[i]+step for i in ids]
            samples = row['samples_us']
            geometry = page_geometry(allocated_pages(current, 64, step), current, 64)
            if (any(row[k] != shape[k] for k in ('rows','q_heads','kv_heads','page_size'))
                    or row['decode_steps'] != step or row['sequence_lengths'] != current
                    or row['max_length'] != max(current) or tuple(row['page_geometry']) != geometry
                    or geometry[1] != sum((n+63)//64 for n in current)
                    or (step == 1 and tuple(geometries[owner]) != geometry)
                    or len(samples) != 11 or not all(isfinite(t) and t > 0 for t in samples)
                    or row['median_us'] != median(samples)):
                raise ValueError(f'Incomplete FP8 FA3 grid: replica {owner} step {step}')
            medians.append(median(samples))
        result.append(medians)
    return result


def cost(report, prompts_sha, lengths, first_geometry, probe_sha):
    return mean(series(report, prompts_sha, lengths, [first_geometry], probe_sha, [list(range(128))])[0])


def provenance(workload_sha):
    import decode_page_table
    return dict(workload_sha256=workload_sha, producer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                allocator_sha256=sha256(Path(decode_page_table.__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
    from bs128_frozen import IMAGE_ID, materialize_prompts
    import os
    import re
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trace', type=Path, help='CPU sidecar for executed row order, mandatory for DP2')
    args = parser.parse_args()
    image = os.environ['BS128_IMAGE_ID']
    seed = os.environ['BS128_SEED_SHA256']
    if image != IMAGE_ID or not re.fullmatch('[0-9a-f]{64}', seed):
        raise ValueError('Expected original native Qwen3.5 image ID and pinned seed digest')
    raw = sys.stdin.buffer.read()
    prompts = materialize_prompts(raw)
    orders = None
    if args.trace:
        record = json.loads(args.trace.read_bytes())
        identity = record['identity']
        if (identity['image'] != image or identity['workload_sha256'] != sha256(raw).hexdigest() or
                identity['prompts_sha256'] != sha256(prompts).hexdigest() or record['seed_sha256'] != seed):
            raise ValueError('CPU trace provenance mismatch')
        orders = decode_orders(record['decisions'], [len(p['input_ids']) for p in json.loads(prompts)])
    result = measure(prompts, orders)
    result.update(image=image, seed_sha256=seed, orders=orders or [list(range(128))],
                  **provenance(sha256(raw).hexdigest()))
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)
