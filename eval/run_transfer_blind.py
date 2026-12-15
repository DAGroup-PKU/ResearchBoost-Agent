"""Run a source-tree RBA experiment and verify its frozen output in a separate invocation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile, TemporaryDirectory

from blind_claude import propose
from blind_loop import Observation, optimize, verify_transfer
from transfer_revision import revision, tree_digest, tree_evaluator, tree_proposal


CONTRACTS = {
    "bs8": "Optimize Qwen3.5-397B-A17B serving with SGLang, batch size 8 on eight GPUs. Minimize decode time per token while preserving generation correctness.",
    "bs128": "Optimize Qwen3.5-397B-A17B serving with SGLang, batch size 128 on two eight-GPU nodes. Minimize decode time per token while satisfying the benchmark's output and time-to-first-token checks.",
    "sft": "Optimize Qwen3.5-122B-A10B supervised fine-tuning with Megatron and slime on two eight-GPU nodes. Minimize steady training step time while preserving the workload and training correctness.",
    "rollout_eplb": "Optimize Qwen3.5-397B-A17B rollout serving expert placement and rebalancing in SGLang across 16 GPUs (EP16). Minimize total decode step latency across shifting routing windows while preserving exact expert computation and memory limits.",
    "mopd_delta": "Optimize online student-to-rollout weight delta transfer for Qwen3.5-122B-A10B in SGLang across 8 GPUs. Minimize end-to-end weight update wall time while preserving exact numerical parameter fidelity.",
    "pd_switch": "Optimize disaggregated prefill/decode role allocation and switching for Qwen3.5-397B-A17B in SGLang across 16 GPUs. Minimize total serving makespan across bursty prefill and decode waves while meeting TTFT/TPOT constraints and preserving generation correctness.",
}

CASE_PROFILE_FIELDS = {
    "bs8": (
        "pre_pool_free_gib",
        "kv_pool_gib",
        "post_pool_free_gib",
        "backup_gib",
        "pre_pool_backup_gib",
        "post_pool_backup_gib",
        "oom_stage",
        "oom_rank",
        "oom_requested_gib",
        "oom_free_gib",
        "moe_ms",
        "attn_ms",
        "gdn_ms",
        "comm_ms",
        "sampling_ms",
        "other_ms",
        "expert_load_skew",
    ),
    "bs128": (
        "covered_device_us",
        "exposed_dispatch_us",
        "peak_rank_kernel_us",
        "prefill_batches",
        "decode_batches",
        "dp",
        "attn_tp",
        "ep",
        "attn_cp",
        "comm_total_us",
        "comm_xnode_us",
        "comm_intranode_us",
        "comm_ops_per_step",
    ),
    "sft": (
        "covered_mesh_us",
        "max_optimizer_us",
        "min_optimizer_us",
        "stage0_peak_gib",
        "stage1_peak_gib",
        "stage0_headroom_gib",
        "stage1_headroom_gib",
        "stage0_usable_hbm_budget_gib",
        "stage1_usable_hbm_budget_gib",
        "ddp_buffer_gib",
        "optimizer_gpu_live_gib",
        "schedule_peak_delta_gib",
        "stage0_activation_peak_gib",
        "stage1_activation_peak_gib",
        "over_budget_rank_count",
        "stage0_over_budget_bytes",
        "stage1_over_budget_bytes",
    ),
    "rollout_eplb": (
        "permanent_extra_hbm_bytes",
        "max_peak_allocated_gib",
        "max_peak_reserved_gib",
        "sm_preemption_penalty_ms",
        "event_count",
    ),
    "mopd_delta": (
        "makespan_ms",
        "mean_group_release_ms",
        "p99_latency_ms",
        "peak_hbm_gib",
        "peak_dram_gib",
        "nvme_reads",
        "nvme_bg_reads",
        "pcie_h2d_ops",
        "nvlink_copies",
        "gpu_applies",
        "gpu_reverts",
        "score_batches",
        "sync_events",
    ),
    "pd_switch": (
        "makespan_ms",
        "mean_group_release_ms",
        "p99_group_release_ms",
        "peak_hbm_gib",
        "peak_reserved_gib",
        "prefill_batches",
        "decode_steps",
        "f_mode_steps",
        "role_switches",
        "kv_transfers",
        "kv_offloads",
        "total_kv_migrated_gib",
        "total_kv_offloaded_gib",
    ),
}


def trusted_worker(command, case, timeout):
    """Only the trusted scorer can issue a verdict. Candidate stdout is not a worker report."""
    executable = Path(command).resolve(strict=True)
    argv = [executable]
    if executable.suffix == ".py" and not os.access(executable, os.X_OK):
        argv = [sys.executable, executable]
    def run(tree, workload):
        with TemporaryDirectory() as folder:
            report = Path(folder) / "verdict.json"
            subprocess.run([*argv, "--case", case, "--tree", tree, "--output", report],
                           input=workload, cwd=folder, check=True, timeout=timeout, stdout=subprocess.DEVNULL)
            record = json.loads(report.read_text())
        if record.pop("workload_sha256") != sha256(workload).hexdigest():
            raise RuntimeError("Scorer used a different workload")
        if not record.get("tree_sha256"):
            raise RuntimeError("Scorer omitted the measured tree digest")
        # Some deployed training workers use the diagnostic name on the wire.
        if record.get("failure") == "coverage_gap":
            record["failure"] = "unsupported"
        observation = Observation(**record)
        if type(observation.valid) is not bool or (not observation.valid and observation.failure is None):
            raise ValueError("Scorer omitted the candidate outcome")
        return observation
    return run


def save_new(path, record):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(record, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class CoverageGap(RuntimeError):
    """Private repair record. No validity verdict can be issued for this source."""

    def __init__(self, record):
        super().__init__("CPU evaluator lacks coverage; the exact revision is pending replay")
        self.record = record


def select(case, seed, digest, public, holdout, cpu, rounds, seconds, *, proposal=propose, task=None, resume=None, expose_profile=False):
    if not public or not holdout or public == holdout:
        raise ValueError("Provide distinct, nonempty public and held-out workloads")
    task = CONTRACTS[case] if task is None else task
    if not task.strip():
        raise ValueError("Empty public task")
    identity = dict(case=case, seed_sha256=digest, task_sha256=sha256(task.encode()).hexdigest(),
                    public_sha256=sha256(public).hexdigest(), holdout_sha256=sha256(holdout).hexdigest())
    if expose_profile:
        identity["expose_profile"] = True
    if resume is not None and (resume.get("experiment") != identity or resume.get("rounds") != rounds or
                               resume.get("budget_seconds") != seconds):
        raise ValueError("Pending revision belongs to a different experiment")
    saved = resume["proposals"] if resume is not None else []
    journal = []
    propose_tree = tree_proposal(seed, digest, proposal)
    score = tree_evaluator(seed, digest, cpu)

    def next_proposal(task, current, feedback, *, timeout):
        # Re-evaluate the identical sequence of patches after a repair. A previous
        # model response can only be reused against the same source and feedback.
        context = sha256(json.dumps([current, feedback], sort_keys=True, allow_nan=False).encode()).hexdigest()
        if len(journal) < len(saved):
            entry = saved[len(journal)]
            if entry["context_sha256"] != context:
                raise ValueError("Prior public feedback changed after repair; start a fresh blind run")
            answer = entry["answer"]
            model_seconds = entry["model_seconds"]
        else:
            start = time.monotonic()
            answer = propose_tree(task, current, feedback, timeout=timeout)
            model_seconds = time.monotonic() - start
        journal.append(dict(context_sha256=context, answer=answer, model_seconds=model_seconds))
        return answer

    def checked_score(source, workload, split):
        observed = score(source, workload)
        if observed.failure == "unsupported":
            raise CoverageGap(dict(experiment=identity, rounds=rounds, budget_seconds=seconds, split=split, source=source,
                                   tree_sha256=observed.tree_sha256, proposals=journal.copy()))
        return observed

    profile_fields = CASE_PROFILE_FIELDS.get(case, ()) if expose_profile else ()
    selected = optimize(task, revision(digest), lambda src: checked_score(src, public, "public"),
                        lambda src: checked_score(src, holdout, "holdout"), rounds=rounds,
                        budget_seconds=seconds - sum(e["model_seconds"] for e in saved), proposal=next_proposal,
                        profile_fields=profile_fields)
    return dict(**identity, selected=selected)


def verify(case, seed, digest, frozen, holdout, cpu, gpu):
    if (case, digest, sha256(holdout).hexdigest()) != (
            frozen["case"], frozen["seed_sha256"], frozen["holdout_sha256"]):
        raise ValueError("Frozen experiment identity changed")
    def evaluator(worker, device):
        evaluate = tree_evaluator(seed, digest, worker)
        def checked(source, workload):
            observation = evaluate(source, workload)
            if observation.failure == "unsupported":
                raise RuntimeError(f"{device} holdout lacks evaluator coverage for {observation.tree_sha256}; "
                                   "retry verification with the same frozen selection after repair")
            return observation
        return checked

    return verify_transfer(frozen["selected"], revision(digest), holdout,
                           evaluator(cpu, "CPU"), evaluator(gpu, "GPU"))


def main(argv=None, *, proposal=propose):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    for phase in ("select", "verify"):
        sub = subs.add_parser(phase)
        sub.add_argument("--case", choices=CONTRACTS, required=True)
        sub.add_argument("--seed", type=Path, required=True)
        sub.add_argument("--seed-sha256", required=True)
        sub.add_argument("--holdout", type=Path, required=True)
        sub.add_argument("--cpu-worker", type=Path, required=True)
        sub.add_argument("--worker-timeout", type=int, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if phase == "select":
            sub.add_argument("--public", type=Path, required=True)
            sub.add_argument("--resume-pending", type=Path, help="Retry the frozen unscored proposal after repair")
            sub.add_argument("--task-file", type=Path, help="Frozen public task statement")
            sub.add_argument("--rounds", type=int, required=True)
            sub.add_argument("--seconds", type=int, required=True)
            sub.add_argument("--expose-profile", action="store_true",
                             help="Expose whitelisted public profiler measurements in RBA feedback")
        else:
            sub.add_argument("--frozen", type=Path, required=True)
            sub.add_argument("--gpu-worker", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if tree_digest(args.seed) != args.seed_sha256:
        raise ValueError("Public seed differs from the pinned source tree")
    cpu = trusted_worker(args.cpu_worker, args.case, args.worker_timeout)
    holdout = args.holdout.read_bytes()
    if args.phase == "select":
        resume = json.loads(args.resume_pending.read_text()) if args.resume_pending else None
        try:
            result = select(args.case, args.seed, args.seed_sha256, args.public.read_bytes(), holdout,
                            cpu, args.rounds, args.seconds, proposal=proposal,
                            task=args.task_file.read_text() if args.task_file else None, resume=resume,
                            expose_profile=args.expose_profile)
        except CoverageGap as exc:
            fingerprint = sha256(json.dumps(exc.record, sort_keys=True).encode()).hexdigest()
            pending = args.output.with_name(f"{args.output.name}.pending-{fingerprint}.json")
            try:
                save_new(pending, exc.record)
            except FileExistsError:
                if json.loads(pending.read_text()) != exc.record:
                    raise
            raise RuntimeError(f"Coverage repair pending at {pending}; retry with --resume-pending") from exc
    else:
        result = verify(args.case, args.seed, args.seed_sha256, json.loads(args.frozen.read_text()), holdout,
                        cpu, trusted_worker(args.gpu_worker, args.case, args.worker_timeout))
    save_new(args.output, result)


if __name__ == "__main__":
    main()
