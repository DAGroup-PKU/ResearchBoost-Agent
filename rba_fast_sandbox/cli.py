"""Unified CLI for `rba_fast_sandbox` (`rba-sandbox` / `python3 -m rba_fast_sandbox`).

Subcommands:
  - `rba-sandbox env`: output/export shared NVMe compile cache environment variables
  - `rba-sandbox cow checkout|ensure-writable|diff|destroy`: `<2ms` Sparse COW workspaces
  - `rba-sandbox warm start|run|stop|status`: pre-warmed CPU Zygote & GPU Warm-CUDA probe daemon
  - `rba-sandbox check --stage auto|compile|func|timing|cold`: Two-Stage Micro-Lease & cold guardrail
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Sequence

from rba_fast_sandbox.cache_env import NVMeCompileCache
from rba_fast_sandbox.cow import SparseCOWCache
from rba_fast_sandbox.lease import TwoStageMicroLease
from rba_fast_sandbox.warm_slot import WarmProbeDaemon


def _split_double_dash(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    items = list(argv)
    if "--" in items:
        idx = items.index("--")
        return items[:idx], items[idx + 1 :]
    return items, []


def _cmd_env(args: argparse.Namespace) -> int:
    cache = NVMeCompileCache(args.cache_dir, apply_to_env=False, override=args.override)
    if args.json:
        print(json.dumps(cache.env, indent=2, sort_keys=True))
    else:
        sys.stdout.write(cache.shell_exports())
    return 0


def _cmd_cow(args: argparse.Namespace) -> int:
    cache = SparseCOWCache(cache_root=args.cache_root, ws_parent=args.ws_parent)
    sub = args.cow_cmd

    if sub == "checkout":
        t0 = time.perf_counter()
        base = args.base
        if os.path.isdir(base) and not args.commit and not args.snapshot:
            ro_base = os.path.realpath(base)
            tree_mode = "direct_ro_dir"
            hit = True
        else:
            ro_base, tree_mode, hit = cache.ensure_ro_base(
                repo=base if not os.path.isdir(base) else "",
                base_sha=args.commit or "",
                local_dir=base if os.path.isdir(base) else None,
            )
        ws = cache.create_sparse_cow_workspace(
            ro_base,
            target_rel_paths=args.writable or (),
            ws_parent=cache.ws_parent,
            real_top_dirs=args.real_top_dir or (),
            prefix=args.prefix,
        )
        checkout_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "ws": ws,
                        "ro_base": ro_base,
                        "tree_mode": tree_mode,
                        "cache_hit": hit,
                        "checkout_ms": checkout_ms,
                    }
                )
            )
        else:
            print(ws)
        return 0

    if sub == "ensure-writable":
        paths = [cache.ensure_writable_path(args.ws, p) for p in args.paths]
        if args.json:
            print(json.dumps({"ok": True, "ws": args.ws, "paths": paths}))
        else:
            for p in paths:
                print(p)
        return 0

    if sub == "diff":
        patch = cache.extract_workspace_diff(args.ws, ro_base=args.base, context_lines=args.context)
        if args.json:
            print(json.dumps({"ok": True, "ws": args.ws, "diff": patch}))
        else:
            sys.stdout.write(patch)
        return 0

    if sub == "destroy":
        destroy_ms = cache.destroy_workspace(args.ws)
        if args.json:
            print(json.dumps({"ok": True, "ws": args.ws, "destroy_ms": destroy_ms}))
        return 0

    return 2


def _cmd_warm(args: argparse.Namespace, rest: list[str]) -> int:
    sub = args.warm_cmd
    if sub == "stop":
        if args.mode == "all":
            stopped_map = WarmProbeDaemon.stop_all([args.socket] if args.socket else ())
            if args.json:
                print(json.dumps({"ok": True, "stopped": stopped_map}))
            else:
                print(f"rba-sandbox warm (all): stopped {len(stopped_map)} daemon(s)")
            return 0
        daemon = WarmProbeDaemon(mode=args.mode, sock_path=args.socket)
        stopped = daemon.stop()
        if args.json:
            print(json.dumps({"ok": True, "mode": args.mode, "stopped": stopped, "socket": daemon.sock_path}))
        else:
            print(f"rba-sandbox warm ({args.mode}): {'stopped' if stopped else 'not running'}")
        return 0

    daemon = WarmProbeDaemon(
        mode=args.mode,
        sock_path=args.socket,
        python_bin=getattr(args, "python", None),
        cache_dir=getattr(args, "cache_dir", None),
        idle_timeout_s=getattr(args, "idle_timeout", None),
        preload_heavy=not getattr(args, "no_preload_heavy", False),
    )

    if sub == "start":
        st = daemon.start()
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            print(
                f"rba-sandbox warm ({daemon.mode}): ready pid={st.get('worker_pid')} "
                f"warm_ms={st.get('warm_ms')} sock={daemon.sock_path}"
            )
        return 0 if st.get("ok") else 1

    if sub == "status":
        st = daemon.status()
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            if st.get("running"):
                print(
                    f"rba-sandbox warm ({daemon.mode}): running worker_pid={st.get('worker_pid')} "
                    f"calls={st.get('calls')} hits={st.get('cache_hits', 0)} respawns={st.get('respawns')}"
                )
            else:
                print(f"rba-sandbox warm ({daemon.mode}): not running ({daemon.sock_path})")
        return 0 if st.get("running") else 1

    if sub == "run":
        script_args = list(args.args or ()) + list(rest)
        script_path = args.script
        if not script_path and not args.code and script_args and os.path.isfile(script_args[0]):
            script_path = script_args.pop(0)
        if not script_path and args.code is None:
            sys.stderr.write("rba-sandbox warm run: specify --script FILE or --code CODE\n")
            return 2

        res = daemon.run(
            script_path=script_path,
            code=args.code,
            repo_dir=args.tree or "",
            args=script_args,
            timeout=args.timeout,
            use_cow=args.cow,
            cow_writable=args.writable or [],
            cache_key=args.cache_key,
            auto_cache=args.auto_cache,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            if res.get("stdout"):
                sys.stdout.write(res["stdout"])
            if res.get("stderr"):
                sys.stderr.write(res["stderr"])
            sys.stderr.write(
                f"[rba-sandbox warm {res.get('exec_mode', args.mode)} rc={res.get('rc')} "
                f"elapsed={res.get('elapsed_ms')}ms evicted={res.get('evicted_modules', 0)} "
                f"cache_hit={res.get('result_cache_hit', False)}]\n"
            )
        return int(res.get("rc", 0 if res.get("ok") else 1))

    return 2


def _cmd_check(args: argparse.Namespace, rest: list[str]) -> int:
    lease = TwoStageMicroLease(
        sock_path=args.lease_sock,
        lock_file=args.lock_file,
        owner=args.owner,
        task=args.task,
        gpus=args.gpus,
        vram_budget_gib=args.vram_gib,
        shared_ok=args.shared_ok,
    )
    stage = "cold" if (args.final or args.stage == "cold") else args.stage
    cmd_tail: list[str] | None = rest if rest else None

    if stage == "cold":
        target = cmd_tail or args.timing_cmd or args.func_cmd or args.compile_cmd
        if not target:
            sys.stderr.write("rba-sandbox check --stage cold/--final: provide command after --\n")
            return 2
        receipt = lease.run_cold_isolated(
            target,
            cwd=args.tree or None,
            timeout_s=args.timeout,
            strict_timing=args.strict_timing,
        )
    elif stage == "compile":
        if not args.syntax_file and not args.compile_cmd and not cmd_tail:
            sys.stderr.write("rba-sandbox check --stage compile: provide --syntax-file, --compile-cmd, or -- CMD\n")
            return 2
        receipt = lease.run_pipeline(
            syntax_files=args.syntax_file or (),
            stage_a_compile=args.compile_cmd or cmd_tail,
            cwd=args.tree or None,
            timeout_s=args.timeout,
        )
    elif stage == "func":
        target = args.func_cmd or cmd_tail
        if not target:
            sys.stderr.write("rba-sandbox check --stage func: provide --func-cmd or -- CMD\n")
            return 2
        receipt = lease.run_pipeline(
            syntax_files=args.syntax_file or (),
            stage_b_func=target,
            func_needs_gpu=args.func_needs_gpu,
            cwd=args.tree or None,
            timeout_s=args.timeout,
        )
    elif stage == "timing":
        target = args.timing_cmd or cmd_tail
        if not target:
            sys.stderr.write("rba-sandbox check --stage timing: provide --timing-cmd or -- CMD\n")
            return 2
        receipt = lease.run_pipeline(
            syntax_files=args.syntax_file or (),
            stage_c_timing=target,
            cwd=args.tree or None,
            timeout_s=args.timeout,
            strict_timing=args.strict_timing,
        )
    else:  # auto
        if not any((args.syntax_file, args.compile_cmd, args.func_cmd, args.timing_cmd, cmd_tail)):
            sys.stderr.write(
                "rba-sandbox check --stage auto: provide at least one of --syntax-file, --compile-cmd, --func-cmd, --timing-cmd, or -- CMD\n"
            )
            return 2
        receipt = lease.run_pipeline(
            syntax_files=args.syntax_file or (),
            stage_a_compile=args.compile_cmd,
            stage_b_func=args.func_cmd,
            stage_c_timing=args.timing_cmd or cmd_tail,
            func_needs_gpu=args.func_needs_gpu,
            cwd=args.tree or None,
            timeout_s=args.timeout,
            strict_timing=args.strict_timing,
        )

    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        for st_key in ("stage_a", "stage_b", "stage_c", "result"):
            st_obj = receipt.get(st_key)
            if isinstance(st_obj, dict):
                if st_obj.get("stdout"):
                    sys.stdout.write(st_obj["stdout"])
                if st_obj.get("stderr"):
                    sys.stderr.write(st_obj["stderr"])
                elif st_obj.get("error"):
                    sys.stderr.write(st_obj["error"] + "\n")
        sys.stderr.write(
            f"[rba-sandbox check stage={stage} ok={receipt.get('ok')} failed_stage={receipt.get('failed_stage')} "
            f"gpu_lock={receipt.get('gpu_lock_acquired')} held_ms={receipt.get('gpu_lock_held_ms')} "
            f"cold={receipt.get('cold_isolated')}]\n"
        )
    return int(receipt.get("rc", 0 if receipt.get("ok") else 1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rba-sandbox",
        description="Unified Fast Sandbox CLI (Sparse COW, Warm Probe Daemon, NVMe Compile Cache, Two-Stage Micro-Lease)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. env
    p_env = sub.add_parser("env", help="Configure & print shared NVMe compile cache exports")
    p_env.add_argument("--cache-dir", default=None, help="Root directory for Triton/Inductor/CUDA/ccache")
    p_env.add_argument("--override", action="store_true", help="Override already-set cache env variables")
    p_env.add_argument("--json", action="store_true", help="Output JSON instead of shell export statements")

    # 2. cow
    p_cow = sub.add_parser("cow", help="Zero-privilege <2ms Sparse Copy-on-Write workspaces")
    p_cow.add_argument("--cache-root", default=None)
    p_cow.add_argument("--ws-parent", default=None)
    cow_sub = p_cow.add_subparsers(dest="cow_cmd", required=True)

    c_co = cow_sub.add_parser("checkout", help="Create a Sparse COW workspace")
    c_co.add_argument("--base", required=True, help="Local directory, git repo, or mirror repo slug")
    c_co.add_argument("--commit", default="", help="Git commit/ref to materialize into RO cache first")
    c_co.add_argument("--snapshot", action="store_true", help="Snapshot plain directory into RO cache first")
    c_co.add_argument("--writable", action="append", default=[], help="Relative file path to pre-copy writable")
    c_co.add_argument("--real-top-dir", action="append", default=[], help="Top-level directory to materialize real")
    c_co.add_argument("--prefix", default="cow_")
    c_co.add_argument("--json", action="store_true")

    c_ew = cow_sub.add_parser("ensure-writable", help="Break symlinks on demand for relative paths inside a COW ws")
    c_ew.add_argument("--ws", required=True)
    c_ew.add_argument("--json", action="store_true")
    c_ew.add_argument("paths", nargs="+")

    c_df = cow_sub.add_parser("diff", help="Extract <1ms unified diff against ro_base")
    c_df.add_argument("--ws", required=True)
    c_df.add_argument("--base", default=None, help="Optional explicit ro_base (auto-detected from sidecar)")
    c_df.add_argument("--context", type=int, default=3)
    c_df.add_argument("--json", action="store_true")

    c_rm = cow_sub.add_parser("destroy", help="Destroy a Sparse COW workspace in <0.3ms")
    c_rm.add_argument("--ws", required=True)
    c_rm.add_argument("--json", action="store_true")

    # 3. warm
    p_warm = sub.add_parser("warm", help="Pre-warmed CPU Zygote / GPU Warm-CUDA inner-loop probe daemon")
    warm_sub = p_warm.add_subparsers(dest="warm_cmd", required=True)

    for wname in ("start", "status", "stop", "run"):
        wp = warm_sub.add_parser(wname)
        wp.add_argument("--mode", choices=["cpu", "gpu", "all"] if wname == "stop" else ["cpu", "gpu"], default="cpu")
        wp.add_argument("--socket", default=None)
        wp.add_argument("--json", action="store_true")
        if wname in ("start", "run"):
            wp.add_argument("--python", default=sys.executable)
            wp.add_argument("--cache-dir", default=None)
            wp.add_argument("--idle-timeout", type=float, default=None)
            wp.add_argument("--no-preload-heavy", action="store_true")
        if wname == "run":
            wp.add_argument("--script", default=None)
            wp.add_argument("--code", default=None)
            wp.add_argument("--tree", default="")
            wp.add_argument("--cow", action="store_true", help="Run inside a disposable Sparse COW overlay of --tree")
            wp.add_argument("--writable", action="append", default=[])
            wp.add_argument("--timeout", type=int, default=60)
            wp.add_argument("--cache-key", default=None)
            wp.add_argument("--auto-cache", action="store_true", help="Content-addressed SHA1 probe cache")
            wp.add_argument("args", nargs="*")

    # 4. check
    p_chk = sub.add_parser("check", help="Two-Stage Micro-Lease check runner (compile -> func -> timing | cold)")
    p_chk.add_argument("--stage", choices=["auto", "compile", "func", "timing", "cold"], default="auto")
    p_chk.add_argument("--final", action="store_true", help="Force strict cold-subprocess isolation (--stage cold)")
    p_chk.add_argument("--tree", default="", help="Working directory for check commands")
    p_chk.add_argument("--syntax-file", action="append", default=[], help="Python file for 0-GPU Stage-A AST/bytecode check")
    p_chk.add_argument("--compile-cmd", default=None, help="Stage-A 0-GPU compile shell command")
    p_chk.add_argument("--func-cmd", default=None, help="Stage-B functional check shell command")
    p_chk.add_argument("--timing-cmd", default=None, help="Stage-C exclusive GPU timing shell command")
    p_chk.add_argument("--func-needs-gpu", action="store_true", help="Acquire shared/standard GPU lease in Stage B")
    p_chk.add_argument("--lock-file", default=None, help="Local flock file when UDS lease broker is absent")
    p_chk.add_argument("--lease-sock", default=None, help="Bench-Service v2 UDS broker socket")
    p_chk.add_argument("--owner", default=None)
    p_chk.add_argument("--task", default=None)
    p_chk.add_argument("--gpus", type=int, default=1)
    p_chk.add_argument("--vram-gib", type=float, default=None)
    p_chk.add_argument("--shared-ok", action="store_true")
    p_chk.add_argument("--strict-timing", action="store_true")
    p_chk.add_argument("--timeout", type=float, default=300.0)
    p_chk.add_argument("--json", action="store_true")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    head, rest = _split_double_dash(raw)
    ap = build_parser()
    args = ap.parse_args(head)

    if args.cmd == "env":
        return _cmd_env(args)
    if args.cmd == "cow":
        return _cmd_cow(args)
    if args.cmd == "warm":
        return _cmd_warm(args, rest)
    if args.cmd == "check":
        return _cmd_check(args, rest)
    return 2


if __name__ == "__main__":
    sys.exit(main())
