"""Two unseen combinations of native EP8 assignment edits and replica widths on CPU."""
import argparse
import json
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from bs8_ep8_numeric import bf16, local_contributions, logical_output
from ep8_native_policy import NativeEP8Policy


def exercise(header, candidate, *, replica_width, seed):
    generator = torch.Generator().manual_seed(seed)
    def tensor(*shape):
        return bf16(torch.randn(shape, generator=generator) * .2)
    # Only algebraic placement choices are admissible here. The trusted
    # native template defines all surrounding scalar and device code.
    source = header.read_text()
    comparisons = ("get_ld(own) <= get_ld(bkp)", "get_ld(oth) + 1u < get_ld(cur)")
    if any(source.count(value) != 1 for value in comparisons):
        raise ValueError("Unrecognized reference CUDA implementation")
    expression = re.escape(source)
    for comparison, pattern in zip(comparisons, (
        r"get_ld\(own\)(?: \+ [0-7]u)? (?:<|<=) get_ld\(bkp\)",
        r"get_ld\(oth\) \+ [0-7]u (?:<|<=) get_ld\(cur\)",
    ), strict=True):
        expression = expression.replace(re.escape(comparison), pattern)
    if re.fullmatch(expression, candidate.read_text()) is None or not 1 <= replica_width <= 32:
        raise ValueError("Change outside the supported numerical primitive")
    policy = NativeEP8Policy(candidate, reference_header=header)
    layouts = [list(range(r*64, (r+1)*64)) + [((r-1-j%7)%8)*64+j for j in range(replica_width)] for r in range(8)]
    x, router = tensor(8, 32), tensor(512, 32)
    scores = x @ router.T
    ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :10]
    probs = scores.gather(1, ids).softmax(-1)
    decisions = policy.assign(ids.tolist(), layouts)
    w13, w2 = tensor(512, 32, 32), tensor(512, 32, 16)
    shared = [(tensor(16, 32), tensor(32, 8), tensor(32)) for _ in layouts]
    reference = logical_output(x, ids, probs, w13, w2, shared)
    outputs = [local_contributions(x, ids, probs, layout, slots, w13[layout], w2[layout], shared[r])
               for r, (layout, slots) in enumerate(zip(layouts, decisions, strict=True))]
    actual = torch.stack(outputs).sum(0)
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
    backup_rows = sum(count for bank in decisions for slot, count in bank.items() if slot >= 64)
    if not backup_rows:
        raise RuntimeError("No physical replica was exercised")
    rank, slot = next((r,s) for r, bank in enumerate(decisions) for s in bank if s >= 64)
    layout = layouts[rank]
    corrupt_weights = w2[layout].clone()
    corrupt_weights[slot].zero_()
    bad = actual - outputs[rank] + local_contributions(x, ids, probs, layout, decisions[rank], w13[layout], corrupt_weights, shared[rank])
    if torch.allclose(bad, reference, atol=2e-5, rtol=2e-5):
        raise RuntimeError("Corrupted resident output passed the independent numerical oracle")
    return dict(width=replica_width, seed=seed, shape=list(actual.shape), replica_rows=backup_rows,
                max_abs_error=(actual-reference).abs().max().item(),
                corrupt_max_abs_error=(bad-reference).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument("--candidate-header", type=Path)
    parser.add_argument("--replica-width", type=int)
    parser.add_argument("--seed", type=int, default=841)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.candidate_header:
        if args.replica_width is None:
            parser.error("--candidate-header requires --replica-width")
        results = [exercise(args.header, args.candidate_header, replica_width=args.replica_width, seed=args.seed)]
    else:
        results = []
        with TemporaryDirectory() as temp:
            candidate = Path(temp) / "policy.cuh"
            for tie, second, width, seed in [
                    ("get_ld(own) < get_ld(bkp)", "get_ld(oth) + 2u < get_ld(cur)", 19, 841),
                    ("get_ld(own) + 1u <= get_ld(bkp)", "get_ld(oth) + 3u < get_ld(cur)", 27, 1977)]:
                source = args.header.read_text().replace("get_ld(own) <= get_ld(bkp)", tie)
                candidate.write_text(source.replace("get_ld(oth) + 1u < get_ld(cur)", second))
                results.append(exercise(args.header, candidate, replica_width=width, seed=seed))
    print(json.dumps(results))
