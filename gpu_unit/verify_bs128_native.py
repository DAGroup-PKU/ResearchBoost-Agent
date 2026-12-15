"""Run the original BS128 native judge, recording effective topology before each phase."""
import argparse
from array import array
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys


def adjudicate(report):
    """Distinguish completed candidate failures from incomplete reference or worker measurements."""
    if not report.get("ended_utc"):
        raise ValueError("native benchmark has not finalized")
    candidate = report["candidate"]
    for side in (report["reference"], candidate):
        timing = side["timing"]
        windows = timing["unit_ms_windows"]
        if not (timing["valid"] and timing["batch_size"] == 128 and len(windows) == 3
                and all(math.isfinite(value) and value > 0 for value in windows)):
            raise ValueError("incomplete BS128 timing")
    if type(candidate['gate2_pass']) is not bool:
        raise ValueError('Missing judge verdict')
    failure = quality_failure(candidate)
    elapsed = candidate["timing"]["unit_ms_mean"]
    if not math.isfinite(elapsed) or elapsed <= 0 or not math.isclose(
            elapsed, sum(candidate['timing']['unit_ms_windows']) / 3, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("invalid native mean latency")
    return dict(valid=failure is None, failure=failure, elapsed_ms=elapsed if failure is None else None)


def quality_failure(candidate):
    """Recompute measured Gate 2 independently of the decode timing windows."""
    if candidate["status"] != "OK":
        raise ValueError("incomplete native candidate run")
    forcing = candidate["forcing"]
    scoring = candidate["samples_gate3"]
    for meta in (forcing["meta"], scoring["meta"]):
        if (meta["n_req"] != 128 or meta["n_tok"] != 128 or meta["errors"]
                or not 0 <= meta["matched_count"] <= 128
                or meta["all_match"] is not (meta["matched_count"] == 128)):
            raise ValueError("incomplete native forced-token replay")
    if not scoring["meta"]["all_match"]:
        raise ValueError("stock reference failed to replay the candidate sample")
    for stats, count in ((forcing["kl"], "positions"), (scoring["agreement"], "tokens")):
        if stats[count] != 16384 or stats["missing"]:
            raise ValueError("incomplete native scoring")
    if not all(math.isfinite(scoring["agreement"][key])
               for key in ("agree_abs_mean", "agree_abs_p99", "inside_ref_top20")):
        raise ValueError("nonfinite native Gate 3 metric")
    ratios = [forcing["kl_mean_ratio"], forcing["kl_p99_ratio"], candidate["ttft_ratio"]]
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in ratios) or ratios[2] <= 0:
        raise ValueError("nonfinite native Gate 2 metric")
    output_ok = forcing["meta"]["all_match"] and max(ratios[:2]) <= 1.8
    latency_ok = ratios[2] <= 1.15
    if 'gate2_pass' in candidate and candidate['gate2_pass'] is not (output_ok and latency_ok):
        raise ValueError("native Gate 2 verdict disagrees with the recorded measurements")
    if not output_ok:
        return "incorrect_output"
    if not latency_ok:
        return "latency_limit"
    return None


def check_result(report):
    verdict = adjudicate(report)
    if not verdict["valid"]:
        raise ValueError(f"native Gate 2 failed: {verdict['failure']}")


def check_source(row, phase, rank, model_sha, expected_source):
    model = '/opt/researchboost/assets/Qwen3.5-397B-A17B'
    if (row['phase'] != phase or row['rank'] != rank or row['model_path'] != model
            or row['model_sha256'] != model_sha or row['geometry'] != [60, 512, 4096, 10]
            or 'Qwen3_5MoeForConditionalGeneration' not in row['architectures']
            or 'dummy' in row['load_format'].lower()):
        raise ValueError(f'{phase}: wrong model on rank {rank}')
    for field in expected_source:
        if (row[field+'_sha256'] != expected_source[field] or
                Path(row[field]).is_relative_to('/cand') != (phase == 'phase2_cand')):
            raise ValueError(f'{phase}: wrong {field} source on rank {rank}')


def source_hashes(tree):
    root = Path(tree) / 'python/sglang/srt'
    return dict(scheduler=sha256((root/'managers/scheduler.py').read_bytes()).hexdigest(),
                parser=sha256((root/'server_args.py').read_bytes()).hexdigest(),
                implementation=sha256((root/'models/qwen3_5.py').read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--expected-dp", type=int, choices=[1, 2, 4, 8, 16], required=True)
    options, args = parser.parse_known_args()
    # One writer per attention replica. Each request has its own tag and is
    # served by one replica. The original scorer expects the rank0 filename.
    source = options.judge.read_text()
    old = "if rank == 0:\n                    self._record(row, p, pos, force, tag, rank, st)"
    if source.count(old) != 1:
        raise ValueError("unexpected native recording implementation")
    source = source.replace(old, 'if rank % int(os.environ.get("TL_ATTN_GROUP_WIDTH", "16")) == 0:\n                    self._record(row, p, pos, force, tag, 0, st)')
    # Both workers import this module when dill deserializes the processor.
    # /tmp is private to each node/container and exists throughout every phase.
    module_path = Path("/tmp/native_bs128.py")
    module_path.write_text(source)
    frozen = os.environ.get('TL_FROZEN_SHA')
    if frozen:
        observer = Path(__file__).with_name('bs128_native_observer.py')
        module_path.with_name('sitecustomize.py').write_bytes(observer.read_bytes())
        # Leaders can compare observed Req.origin_input_ids with the exact
        # mounted workload without publishing token IDs or relying on rid order.
        prompts = json.loads(Path('/work/prompts_visible_bs128.json').read_bytes())
        index = {}
        for rid, prompt in enumerate(prompts):
            ids = prompt['input_ids']
            key = sha256(array('q', ids).tobytes()).hexdigest()
            index.setdefault(key, []).append([rid, len(ids)])
        if len(prompts) != 128:
            raise ValueError('Wrong BS128 native prompt count')
        module_path.with_name('bs128_prompt_index.json').write_text(json.dumps(index))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(module_path.parent), os.environ.get("PYTHONPATH"))))
    spec = importlib.util.spec_from_file_location("native_bs128", module_path)
    judge = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = judge
    spec.loader.exec_module(judge)
    launch, ready = judge.launch_sglang_node, judge.wait_server_ready
    phases = {}
    sources = {}
    if frozen:
        layout = json.loads(Path('/control/inputs.json').read_bytes())['native_layout']
        if (layout['tp_size']*layout['pp_size']*layout['dp_size'] != 16 or
                layout['attn_dp_size'] != options.expected_dp):
            raise ValueError('Incorrect physical world')
        stock = source_hashes(judge.B.reference_tree())
        submitted = source_hashes('/cand/qwen35moe_bs8/sglang')
        model_sha = sha256(Path('/opt/researchboost/assets/Qwen3.5-397B-A17B/config.json').read_bytes()).hexdigest()
    current = None
    out = Path(args[args.index("--out") + 1])

    def tracked_launch(**kwargs):
        nonlocal current
        current = kwargs["log_file"].stem.rsplit("_r", 1)[0]
        dp = options.expected_dp if current == "phase2_cand" else 1
        tp = layout['tp_size'] if frozen and current == 'phase2_cand' else 16
        kwargs["extra_env"] = dict(kwargs["extra_env"], TL_ATTN_GROUP_WIDTH=str(tp // dp))
        if frozen:
            kwargs['extra_env']['TL_BS128_PHASE'] = current
            sources[current] = submitted if current == 'phase2_cand' else stock
            if current == 'phase2_cand':
                kwargs['extra_env']['TL_BS128_CANDIDATE'] = frozen
        return launch(**kwargs)

    def tracked_ready(*pos, **kw):
        status = ready(*pos, **kw)
        if status["status"] == "ok":
            info = status["info"]
            info = info.get("server_args", info)
            expected = {"tp_size": 16, "ep_size": 16, "nnodes": 2,
                        "attn_dp_size": options.expected_dp if current == "phase2_cand" else 1}
            if frozen and current == 'phase2_cand':
                expected = layout
            actual = {key: info.get(key) for key in expected}
            if actual["attn_dp_size"] is None and "dp_size" in info:
                actual["attn_dp_size"] = info["dp_size"] if info.get("enable_dp_attention") else 1
            phases[current] = actual
            (out / "native_topologies.json").write_text(json.dumps(phases, indent=2))
            if actual != expected:
                raise ValueError(f"{current} effective topology {actual}, expected {expected}")
        return status

    judge.launch_sglang_node = tracked_launch
    judge.wait_server_ready = tracked_ready
    sys.argv = [str(options.judge), *args]
    judge.main()
    node = args[args.index('--node-rank') + 1]
    if frozen:
        for log in Path('/tmp').glob('bs128-forward-*.jsonl'):
            with (out / log.name).open('xb') as target:
                target.write(log.read_bytes())
        observed = Path('/tmp/bs128-spans.jsonl')
        if observed.exists():
            (out / f'prefill-spans-node{node}.jsonl').write_bytes(observed.read_bytes())
    if node == '0':
        raw = (out / 'result_397b_ep16_bs128.json').read_bytes()
        report = json.loads(raw)
        if frozen:
            path = Path('/cand/qwen35moe_bs8/sglang/python/sglang/srt/managers/scheduler.py')
            digest = sha256(path.read_bytes()).hexdigest()
            if 'phase2_cand' not in phases or set(phases) != set(sources) or len(phases) < 2:
                raise ValueError('Missing stock or candidate topology observation')
            for phase, expected in sources.items():
                for rank in range(16):
                    row = json.loads((out / f'source-{phase}-{rank}.json').read_text())
                    check_source(row, phase, rank, model_sha, expected)
            (out / 'native_sources.json').write_text(json.dumps(dict(model_sha256=model_sha, phases=sources)))
            for rank in range(16):
                for mode in ('extend', 'decode'):
                    event = json.loads((out / f'scheduler-{rank}-{mode}.json').read_text())
                    if (event['tree_sha256'], event['scheduler_sha256'], event['rank'], event['mode']) != (
                            frozen, digest, rank, mode) or event['rows'] <= 0:
                        raise ValueError('Native scheduler evidence mismatch')
            # A completed correctness failure is still a measured outcome.
            verdict = adjudicate(report)
            with (out / 'native_verdict.json').open('x') as stream:
                json.dump(dict(tree_sha256=frozen, report_sha256=sha256(raw).hexdigest(), **verdict), stream)
        else:
            check_result(report)


if __name__ == "__main__":
    main()
