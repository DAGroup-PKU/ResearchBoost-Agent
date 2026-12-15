"""Run an EP8 CUDA source control against identical routes and physical backup weights."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from calibrate_ep8 import LowBatchCost, features, measure, synthetic
from ep8_native_policy import NativeEP8Policy


def paired(samples, curve, count):
    if len(samples) != count * 8:
        raise ValueError("Expected one native kernel time from every rank per workload")
    rows = []
    for index in range(count):
        observed = samples[index::count]
        estimates = [curve.estimate(work) for work, _ in observed]
        rows.append(dict(gpu_max_rank_us=max(us for _, us in observed),
                         cpu_max_rank_us=max(estimates) if None not in estimates else None,
                         uncalibrated_ranks=estimates.count(None)))
    return rows


def workloads(seed):
    fit_ids = list(synthetic(seed, 96))
    lanes = torch.arange(80).reshape(8, 10)
    for rank in range(8):
        for span in (10, 21, 32, 43, 56, 64):
            fit_ids.append(rank * 64 + lanes % span)
    test_ids = list(synthetic(seed + 1, 96))
    generator = torch.Generator().manual_seed(seed + 2)
    for span in (19, 39, 49, 55, 63):
        for rank in range(8):
            pool = torch.randperm(64, generator=generator)[:span] + rank * 64
            test_ids.append(torch.stack([pool[torch.randperm(span, generator=generator)[:10]] for _ in range(8)]))
    return fit_ids, test_ids


def coverage(curve, batches, source):
    labels = [list(range(r*64, (r+1)*64)) + [64*((r-1-j%7)%8)+j for j in range(21)] for r in range(8)]
    policy = NativeEP8Policy(source / "hopper_bf16_moe_ep8_h4096.cuh")
    missing = []
    for index, ids in enumerate(batches):
        ranks = policy.assign(ids.tolist(), labels)
        for rank, counts in enumerate(ranks):
            ranges = {slot: (0, 4, n) for slot, n in counts.items()}
            if curve.estimate(ranges) is None:
                missing.append((index, rank, len(counts)))
    return dict(batches=len(batches), missing_batches=len(set(i for i, _, _ in missing)), missing_ranks=len(missing),
                max_uncovered_active_experts=max((c for _, _, c in missing), default=None))


def measure_policy(root, seed):
    from decode_ep8_backup import measure as verify_numerics
    fit_ids, test_ids = workloads(seed)
    policy = NativeEP8Policy(root / "hopper_bf16_moe_ep8_h4096.cuh")
    parity = {}
    for distribution, mixed in (("concentrated", False), ("mixed", True)):
        verified = verify_numerics(root, mixed)["results"][21]
        parity[distribution] = dict(relative_l2=verified["relative_l2"],
                                    changed_assignment=verified["changed_from_reference"])
    return parity, measure(root, fit_ids + test_ids, 21, assignment=policy.assign)


def run(source, calibration, seed, *, check_coverage=False):
    fit_ids, test_ids = workloads(seed)
    old_curve = LowBatchCost.from_record(calibration["entries"]["21"])
    with TemporaryDirectory() as temp:
        edited = Path(temp)
        copyfile(source / "hopper_bf16_moe_smallm.py", edited / "hopper_bf16_moe_smallm.py")
        header = "hopper_bf16_moe_ep8_h4096.cuh"
        code = (source / header).read_text()
        for expr, replacement in (("get_ld(own) <= get_ld(bkp)", "true"), ("get_ld(oth) + 1u < get_ld(cur)", "false")):
            if code.count(expr) != 1:
                raise ValueError("Unrecognized archived policy")
            code = code.replace(expr, replacement)
        (edited / header).write_text(code)
        if check_coverage:
            return {name: coverage(old_curve, test_ids, root) for name, root in (("original", source), ("primary", edited))}
        samples, parity = {}, {}
        # Each separately compiled native extension initializes its own CUDA launch attributes.
        with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            for name, root in (("original", source), ("primary", edited)):
                parity[name], samples[name] = pool.apply(measure_policy, (root, seed))

    count = len(fit_ids) + len(test_ids)
    fit_samples = [dict(features=features(w), us=t) for lane in samples.values()
                   for i, (w, t) in enumerate(lane) if i % count < len(fit_ids)]
    fit = LowBatchCost(fit_samples)
    record = dict(coefficients=fit.coefficients.tolist(), minimum=fit.minimum.tolist(),
                  maximum=fit.maximum.tolist(), samples=len(fit_samples))
    rows = {}
    for label, lane in samples.items():
        result = paired(lane, fit, count)[len(fit_ids):]
        before = paired(lane, old_curve, count)[len(fit_ids):]
        rows[label] = dict(heldout=result, missing_workloads_before=sum(r["uncalibrated_ranks"]>0 for r in before))
    return dict(seed=seed, numerical_parity=parity, device=torch.cuda.get_device_name(), slots=21, rows=8, curve=record,
                fit_batches_per_policy=len(fit_ids), heldout_batches_per_policy=len(test_ids), policies=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--check-coverage", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.source, json.loads(args.calibration.read_text()), args.seed, check_coverage=args.check_coverage)))
