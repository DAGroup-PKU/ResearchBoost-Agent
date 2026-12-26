"""`rba_fast_sandbox` — Zero-dependency universal Fast Sandbox SDK for ResearchBoost-Agent.

Unifies the 4 inner-loop & rollout acceleration pillars across:
  1. Single-Agent RBA (`goal/sandbox/sandbox.sh`)
  2. RBA Async Swarm
  3. Batch Task Formulation
  4. Multi-Turn RLVR Rollouts

while preserving strict cold-subprocess isolation for `judge.sh`, `bench.py check --final`,
`ev submit`, and `scripts/verify_case.py --final`.
"""
from __future__ import annotations

from rba_fast_sandbox.cache_env import (
    COMPILE_CACHE_SUBDIRS,
    NVMeCompileCache,
    configure_compile_cache_env,
    resolve_default_compile_cache_dir,
)
from rba_fast_sandbox.cow import (
    DEFAULT_SKIP_GLOBS,
    DEFAULT_SKIP_NAMES,
    BaseTreeCache,
    SparseCOWCache,
    apply_edits_cow,
    create_sparse_cow_workspace,
    default_cache,
    destroy_workspace,
    ensure_writable_path,
    extract_workspace_diff,
    hardlink_or_copy_tree,
    parse_edits,
)
from rba_fast_sandbox.engine import (
    FastSandboxEngine,
    serve_unix_socket,
)
from rba_fast_sandbox.lease import (
    ManagedLease,
    TimingWindowGuard,
    TimingWindowTaintedError,
    TrainerDrainCoordinator,
    TwoStageMicroLease,
    check_python_syntax_files,
    query_owner_state,
    resolve_stage_lease_policy,
)
from rba_fast_sandbox.warm_slot import (
    WarmProbeDaemon,
    WarmProbeSlot,
    WarmWorkerSlot,
    compute_content_sha1,
    default_sock_path,
    ensure_daemon,
    send_rpc,
    serve_daemon,
    stop_daemon,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # Primary Public SDK
    "FastSandboxEngine",
    "SparseCOWCache",
    "WarmProbeSlot",
    "WarmProbeDaemon",
    "NVMeCompileCache",
    "TwoStageMicroLease",
    "configure_compile_cache_env",
    # Drop-in Compatibility Aliases (fast_sandbox_daemon.py / sparse_cow.py / gpu_claim_uds.py)
    "BaseTreeCache",
    "WarmWorkerSlot",
    "ManagedLease",
    "TimingWindowGuard",
    "TimingWindowTaintedError",
    "TrainerDrainCoordinator",
    "resolve_stage_lease_policy",
    "query_owner_state",
    "check_python_syntax_files",
    "create_sparse_cow_workspace",
    "ensure_writable_path",
    "extract_workspace_diff",
    "destroy_workspace",
    "hardlink_or_copy_tree",
    "default_cache",
    "parse_edits",
    "apply_edits_cow",
    "compute_content_sha1",
    "default_sock_path",
    "ensure_daemon",
    "serve_daemon",
    "stop_daemon",
    "send_rpc",
    "serve_unix_socket",
    "resolve_default_compile_cache_dir",
    "COMPILE_CACHE_SUBDIRS",
    "DEFAULT_SKIP_NAMES",
    "DEFAULT_SKIP_GLOBS",
]
