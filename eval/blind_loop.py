"""Time-bounded model proposals with trusted public evaluation and final holdout."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import subprocess
import time

from blind_claude import propose
from blind_process import CandidateError


@dataclass(frozen=True)
class Observation:
    # Constructed by the trusted scorer. Include only shareable measurements.
    valid: bool
    elapsed_ms: float | None
    profile: dict
    failure: str | None = None
    tree_sha256: str | None = None

    def __post_init__(self):
        if self.failure not in (None, "out_of_memory", "invalid_candidate", "incorrect_output", "latency_limit", "unsupported"):
            raise ValueError("Unknown workload outcome")
        if self.valid and self.failure is not None:
            raise ValueError("Valid workload cannot have a failure outcome")
        if self.valid and (self.elapsed_ms is None or not math.isfinite(self.elapsed_ms)
                           or self.elapsed_ms <= 0):
            raise ValueError("A valid workload needs a finite positive latency")

    _PUBLIC_ENUM_FIELDS = {"oom_stage": frozenset({"pre_pool", "post_pool", "kv_pool"})}

    def public(self, profile_fields):
        profile = {}
        for name in profile_fields:
            if name in self.profile:
                value = self.profile[name]
                if value is None:
                    profile[name] = None
                elif type(value) in (int, float):
                    if not math.isfinite(value):
                        raise ValueError(f"Expected a finite numeric public measurement for {name}")
                    profile[name] = value
                elif isinstance(value, str) and value in self._PUBLIC_ENUM_FIELDS.get(name, ()):
                    profile[name] = value
                else:
                    raise ValueError(f"Expected a numeric public measurement for {name}")
        result = {"valid": self.valid, "elapsed_ms": self.elapsed_ms if self.valid else None,
                  "profile": profile}
        if self.failure is not None:
            result["failure"] = self.failure
        return result


def evaluate_workload(run, *args, oom_types=()):
    """Translate expected workload failures only. Infrastructure errors must stop evaluation."""
    try:
        return run(*args)
    except CandidateError:
        return Observation(False, None, {}, "invalid_candidate")
    except oom_types as exc:
        prof = getattr(exc, "profile", None)
        return Observation(False, None, dict(prof) if isinstance(prof, dict) else {}, "out_of_memory")


def optimize(task, source, public_evaluate, hidden_evaluate, *, rounds,
             budget_seconds, proposal=propose, profile_fields=(), oom_types=()):
    profile_fields = tuple(profile_fields)
    start = time.monotonic()
    def evaluate(candidate):
        return evaluate_workload(public_evaluate, candidate, oom_types=oom_types)

    baseline_digest = sha256(source.encode()).hexdigest()
    best = evaluate(source)
    if best.failure == "unsupported":
        raise ValueError("CPU evaluator does not cover the public baseline")
    baseline_tree = best.tree_sha256
    working_source = source
    history = [{"baseline": best.public(profile_fields)}]
    for _ in range(rounds):
        remaining = budget_seconds - (time.monotonic() - start)
        if remaining <= 0:
            break
        try:
            revision = proposal(task, working_source, history, timeout=remaining)
        except (TimeoutError, subprocess.TimeoutExpired):
            if time.monotonic() - start < budget_seconds:
                raise
            break
        candidate = revision["source"]
        if time.monotonic() - start > budget_seconds:
            break
        observed = evaluate(candidate)
        within_budget = time.monotonic() - start <= budget_seconds
        accepted = within_budget and observed.valid and (not best.valid or observed.elapsed_ms < best.elapsed_ms)
        # Multiple valid source edits may be needed before a workload fits in memory.
        # Keep an OOM revision available for the next proposal without awarding it a score.
        continue_oom = within_budget and best.failure == observed.failure == "out_of_memory"
        history.append({"hypothesis": revision["hypothesis"],
                        "parent_sha256": sha256(working_source.encode()).hexdigest(),
                        "candidate_sha256": sha256(candidate.encode()).hexdigest(),
                        "observation": observed.public(profile_fields), "accepted": accepted})
        if accepted:
            source, best = candidate, observed
        if accepted or continue_oom:
            working_source = candidate
    # No hidden result or label ever returns to the proposal loop.
    frozen = sha256(source.encode()).hexdigest()
    hidden = evaluate_workload(hidden_evaluate, source, oom_types=oom_types) if best.valid else None
    if hidden is not None and hidden.tree_sha256 != best.tree_sha256:
        raise ValueError("Frozen source tree differs between public and hidden evaluations")
    return {"source": source, "sha256": frozen,
            "baseline_tree_sha256": baseline_tree, "candidate_tree_sha256": best.tree_sha256, "baseline_sha256": baseline_digest, "public": history,
            "hidden": asdict(hidden) if hidden is not None else None}

def verify_transfer(result, baseline, workload: bytes, cpu_holdout, gpu_holdout, *, cpu_oom_types=(), gpu_oom_types=()):
    """Evaluate the frozen revision against its original source on the same held-out workload.

    The trusted caller supplies one serialized workload to all measurements and retains the
    resulting profiles. Numerical checks run inside each evaluator.
    """
    source = result["source"]
    if (sha256(source.encode()).hexdigest() != result["sha256"]
            or sha256(baseline.encode()).hexdigest() != result["baseline_sha256"]):
        raise ValueError("Verification source differs from the optimization run")
    if result["hidden"] is None:
        raise ValueError("Optimization did not produce a feasible public candidate")

    if result["hidden"]["valid"] is not True:
        raise ValueError("Frozen revision failed the CPU holdout")
    if result["hidden"]["tree_sha256"] != result.get("candidate_tree_sha256"):
        raise ValueError("Frozen CPU holdout evaluated a different source tree")

    if not isinstance(workload, bytes) or not workload:
        raise ValueError("Expected an immutable verification workload")

    def compare(evaluate, oom_types):
        original = evaluate_workload(evaluate, baseline, workload, oom_types=oom_types)
        candidate = original if source == baseline else evaluate_workload(evaluate, source, workload, oom_types=oom_types)
        for name, observed in (("baseline", original), ("candidate", candidate)):
            if observed.tree_sha256 != result.get(f"{name}_tree_sha256"):
                raise ValueError(f"Verification {name} source tree differs from public evaluation")
        ratio = original.elapsed_ms / candidate.elapsed_ms if original.valid and candidate.valid else None
        return dict(baseline=asdict(original), candidate=asdict(candidate), speedup=ratio,
                    recovered_feasibility=candidate.valid and not original.valid and original.failure != "unsupported",
                    recovered_oom=candidate.valid and original.failure == "out_of_memory")

    cpu = compare(cpu_holdout, cpu_oom_types)
    gpu = compare(gpu_holdout, gpu_oom_types)
    return dict(baseline_sha256=result["baseline_sha256"], candidate_sha256=result["sha256"],
                workload_sha256=sha256(workload).hexdigest(), cpu=cpu, gpu=gpu,
                oom_recovery_transferred=cpu["recovered_oom"] and gpu["recovered_oom"])
