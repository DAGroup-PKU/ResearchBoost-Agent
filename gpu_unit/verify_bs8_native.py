"""Evaluate an already staged BS8 submission with the original 397B timing and forcing workload."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from bs8_preflight import check_judge, checked_server

sys.path.insert(0, "/opt/researchboost/ws/bench")
import bench as B
import judge_stats


def complete(meta):
    flags = meta.get("outputs_match_forced")
    return isinstance(flags, list) and len(flags) == 8 and all(value is True for value in flags)


def check_records(row, key):
    if row.get(key) != 8 * B.WL["max_new_tokens"] or row.get("missing") != []:
        raise ValueError("Incomplete native probability records")
    if any(isinstance(value, float) and not math.isfinite(value) for value in row.values()):
        raise ValueError("Non-finite native probability statistic")


def configure():
    B.CFG["world_size"] = B.CFG["audit"]["max_gpus"] = 8
    B.TIMEOUT["server_ready"] = 2400
    recipe = B.SRV["recipe_args"].copy()
    for option in ("--tp", "--ep"):
        recipe[recipe.index(option) + 1] = "8"
    B.SRV['recipe_args'] = recipe
    check_judge(B)


def evaluate(tree, switches, reference, output, *, prompts=None):
    output.mkdir(parents=True, exist_ok=False)
    configure()
    env, args = B.candidate_switches(str(switches))
    ref_file = reference / "timing_visible.json"
    ref_run = json.loads(ref_file.read_text())
    ref_kl = json.loads((reference / "ref_self_kl.json").read_text())
    check_records(ref_kl, "positions")
    if B.window_problems(ref_run) or len(ref_run["W"]) < 2:
        raise ValueError("Invalid 397B reference windows")
    # Give the original judge its filenames for the 397B reference.
    base = output / "reference"
    base.mkdir()
    (base / "ref_seqs_visible.json").symlink_to(ref_file.resolve())
    (base / "ref_topk_visible").symlink_to((reference / "forced_ref1").resolve())
    (base / "forcing_ref.json").write_text(json.dumps(ref_kl, allow_nan=False))
    with checked_server(B,tree, output / "candidate", "397b-verification", candidate=True, cand_env=env, server_args=args) as srv:
        oom = ('CUDA out of memory', 'torch.cuda.OutOfMemoryError', 'torch.OutOfMemoryError')
        if (srv.status['status'] in ('oom', 'out_of_memory') or
                (srv.status['status'] == 'ERROR' and any(s in srv.status.get('reason', '') for s in oom))):
            return dict(valid=False, failure='out_of_memory', elapsed_ms=None, problems=['native OOM'])
        if srv.status["status"] != "ok":
            raise RuntimeError(f"Candidate server startup: {srv.status['status']}")
        info = srv.status["info"]
        problems = B.audit(info)
        if (info.get("tp_size"), info.get("ep_size")) != (8, 8):
            problems.append("Unexpected TP/EP topology")
        audit_failed = bool(problems)
        if prompts is None:  # Standalone historical comparison only.
            candidate_file, run = B.timed(srv, 'visible', output/'candidate', warmup=1, windows=3)
        else:
            from bs8_prompts import timed
            candidate_file, run, _ = timed(B, srv, output/'candidate', prompts)
        window_errors = B.window_problems(run, B.summary(ref_run))
        problems.extend(window_errors)
        gate2 = B.judge_forcing(srv, "visible", base, output / "candidate")
        if not complete(json.loads((output / "candidate/forced/force_meta.json").read_text())):
            problems.append("Incomplete candidate forced replay")
        if gate2["status"] == "PASS":
            check_records(gate2["kl"], "positions")
        problems.extend(gate2["problems"])
    with checked_server(B,B.reference_tree(), output / "stock", "397b-sample-verification", candidate=False) as srv:
        if srv.status["status"] != "ok" or B.audit(srv.status["info"]):
            raise RuntimeError("397B reference server failed startup or audit")
        stats = []
        for w in range(len(ref_run["W"])):
            folder, meta = B.forced(srv, "visible", ref_file, output / "stock" / f"control_w{w}",
                                    K=B.CFG["forcing"]["score_K"], window=w)
            if not complete(meta):
                raise ValueError("Reference failed to reproduce its forced input")
            stats.append(judge_stats.agreement(ref_file, w, folder))
            check_records(stats[-1], "tokens")
        lps = [r["ref_lp_mean"] for r in stats]
        control = dict(windows=stats, agree_abs_mean_max=max(r["agree_abs_mean"] for r in stats),
                       agree_abs_p99_max=max(r["agree_abs_p99"] for r in stats),
                       agree_signed_mean=mean(r["agree_mean"] for r in stats), ref_lp_mean=mean(lps),
                       ref_lp_sd=stdev(lps), inside_ref_top20_min=min(r["inside_ref_top20"] for r in stats))
        (base / "samples_ref.json").write_text(json.dumps(control, allow_nan=False))
        gate3 = B.judge_samples(srv, "visible", base, candidate_file, output / "stock")
        if gate3.get("judge_failed"):
            raise RuntimeError("Reference could not score candidate samples")
        for w in range(len(run["W"])):
            if not complete(json.loads((output / "stock" / f"scored_w{w}" / "force_meta.json").read_text())):
                raise RuntimeError("Incomplete reference replay of the candidate samples")
        for row in gate3.get("windows", []):
            check_records(row, "tokens")
        problems.extend(gate3["problems"])
    valid = not problems and gate2['status'] == gate3['status'] == 'PASS'
    failure = None
    if not valid:
        if audit_failed:
            failure = 'invalid_candidate'
        elif gate2['status'] != 'PASS' or gate3['status'] != 'PASS' or not window_errors:
            failure = 'incorrect_output'
        else:
            failure = 'latency_limit'
    return dict(valid=valid, failure=failure,
                elapsed_ms=run['unit_ms_mean'] if valid else None, problems=problems, forcing=gate2, samples=gate3,
                timing=B.summary(run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tree", "switches", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument('--prompts', type=Path, help='Expected synthetic prompt token rows')
    args = parser.parse_args()
    result = evaluate(args.tree, args.switches, args.reference, args.output,
                      prompts=json.loads(args.prompts.read_text()) if args.prompts else None)
    (args.output / "verification.json").write_text(json.dumps(result, allow_nan=False))
    print(json.dumps(dict(valid=result["valid"], elapsed_ms=result["elapsed_ms"], problems=result["problems"])))
