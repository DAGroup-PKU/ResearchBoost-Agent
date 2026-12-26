"""Comprehensive automated test suite for `rba_fast_sandbox` and RBA framework integration.

Run with either:
  python3 -m unittest tests/test_rba_fast_sandbox.py
  pytest tests/test_rba_fast_sandbox.py
"""
from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rba_fast_sandbox as fsbx  # noqa: E402
from rba_fast_sandbox import (  # noqa: E402
    BaseTreeCache,
    FastSandboxEngine,
    ManagedLease,
    NVMeCompileCache,
    SparseCOWCache,
    TrainerDrainCoordinator,
    TwoStageMicroLease,
    WarmProbeDaemon,
    WarmProbeSlot,
    WarmWorkerSlot,
    apply_edits_cow,
    configure_compile_cache_env,
    create_sparse_cow_workspace,
    destroy_workspace,
    ensure_writable_path,
    extract_workspace_diff,
    parse_edits,
    resolve_stage_lease_policy,
)

CLI_BIN = str(REPO_ROOT / "bin" / "rba-sandbox")
GIT_ENV = dict(
    os.environ,
    GIT_CONFIG_GLOBAL=os.devnull,
    GIT_CONFIG_NOSYSTEM="1",
    GIT_AUTHOR_NAME="rba-test",
    GIT_AUTHOR_EMAIL="test@rba.local",
    GIT_COMMITTER_NAME="rba-test",
    GIT_COMMITTER_EMAIL="test@rba.local",
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=GIT_ENV,
    ).stdout.strip()


def _snapshot_tree_digests(root: str | Path) -> dict[str, str]:
    root_p = Path(root)
    out: dict[str, str] = {}
    for p in sorted(root_p.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(root_p).as_posix()
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class TestSparseCOWEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache_root = os.path.join(self.tmp.name, "cow_cache")
        self.ws_parent = os.path.join(self.tmp.name, "cow_ws")
        self.cache = SparseCOWCache(cache_root=self.cache_root, ws_parent=self.ws_parent, max_cached_trees=4)

    def test_git_commit_cow_immutability_diff_and_destroy(self) -> None:
        repo = Path(self.tmp.name, "sample_repo")
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        (repo / "kernels").mkdir()
        (repo / "kernels" / "attn.py").write_text("SCALE = 1.0\n", encoding="utf-8")
        (repo / "kernels" / "deep" / "nested").mkdir(parents=True)
        (repo / "kernels" / "deep" / "nested" / "helper.py").write_text("BIAS = 0\n", encoding="utf-8")
        (repo / "untouched" / "sub").mkdir(parents=True)
        (repo / "untouched" / "sub" / "weights_cfg.json").write_text('{"dim": 4096}\n', encoding="utf-8")
        (repo / "obsolete.txt").write_text("remove me\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "init")
        sha = _git(repo, "rev-parse", "HEAD")

        ro_base, hit1 = self.cache.ensure_ro_commit(repo, sha)
        self.assertFalse(hit1)
        ro_base2, hit2 = self.cache.ensure_ro_commit(repo, "HEAD")
        self.assertTrue(hit2)
        self.assertEqual(ro_base, ro_base2)

        before_digests = _snapshot_tree_digests(ro_base)

        ws = self.cache.create_sparse_cow_workspace(ro_base, target_rel_paths=["kernels/attn.py"])
        # Sidecar metadata must live outside ws so tree_digest(ws) has zero extra files
        self.assertEqual(sorted(os.listdir(ws)), sorted(os.listdir(ro_base)))
        self.assertTrue(os.path.islink(os.path.join(ws, "untouched")))
        self.assertFalse(os.path.islink(os.path.join(ws, "kernels", "attn.py")))
        self.assertTrue(os.path.islink(os.path.join(ws, "kernels", "deep")))

        # 1) Edit pre-declared writable file
        Path(ws, "kernels", "attn.py").write_text("SCALE = 0.125\n", encoding="utf-8")

        # 2) Edit UNANNOUNCED deeply nested file via ensure_writable_path -> breaks symlinks safely!
        unannounced = ensure_writable_path(ws, "kernels/deep/nested/helper.py")
        self.assertFalse(os.path.islink(unannounced))
        Path(unannounced).write_text("BIAS = 42\n", encoding="utf-8")

        # 3) Add a brand-new file inside a previously symlinked directory & delete a root symlink
        added = ensure_writable_path(ws, "untouched/sub/new_mod.py")
        Path(added).write_text("NEW_FLAG = True\n", encoding="utf-8")
        os.unlink(os.path.join(ws, "obsolete.txt"))

        # Verify ro_base stayed 100% bit-for-bit immutable!
        after_digests = _snapshot_tree_digests(ro_base)
        self.assertEqual(before_digests, after_digests)

        # Verify <1ms O(modified_dirs) unified diff extraction captures modify, add, and delete
        diff_txt = extract_workspace_diff(ws)
        self.assertIn("-SCALE = 1.0", diff_txt)
        self.assertIn("+SCALE = 0.125", diff_txt)
        self.assertIn("-BIAS = 0", diff_txt)
        self.assertIn("+BIAS = 42", diff_txt)
        self.assertIn("+NEW_FLAG = True", diff_txt)
        self.assertIn("-remove me", diff_txt)

        # Verify apply_edits_cow SEARCH/REPLACE & NEW_FILE helper
        edit_payload = (
            "<<<EDIT_FILE: kernels/attn.py>>>\n"
            "<<<<<<< SEARCH\nSCALE = 0.125\n=======\nSCALE = 0.25\n>>>>>>> REPLACE\n"
            "<<<END_EDIT_FILE>>>\n"
            "<<<NEW_FILE: kernels/extra.py>>>\nX = 9\n<<<END_NEW_FILE>>>"
        )
        parsed = parse_edits(edit_payload)
        app, tot, errs = apply_edits_cow(ws, parsed)
        self.assertEqual((app, tot, errs), (2, 2, []))
        self.assertIn("SCALE = 0.25", Path(ws, "kernels", "attn.py").read_text(encoding="utf-8"))
        self.assertEqual(_snapshot_tree_digests(ro_base), before_digests)

        # Destroy workspace and confirm sidecar + directory are completely gone
        sidecar = f"{ws}.rba_cow.json"
        self.assertTrue(os.path.exists(sidecar))
        destroy_workspace(ws)
        self.assertFalse(os.path.exists(ws))
        self.assertFalse(os.path.exists(sidecar))

    def test_multi_repo_roots_and_plain_snapshot_and_lru(self) -> None:
        composite = Path(self.tmp.name, "multi_root_src")
        for root_name in ("slime", "sglang", "Megatron-LM"):
            sub = composite / root_name / "pkg"
            sub.mkdir(parents=True)
            (sub / "core.py").write_text(f"NAME = '{root_name}'\n", encoding="utf-8")

        ro_snap, hit = self.cache.ensure_ro_snapshot(composite, tag="multi")
        self.assertFalse(hit)
        # Mutating original plain directory must NOT mutate ro_snap
        (composite / "slime" / "pkg" / "core.py").write_text("NAME = 'mutated_src'\n", encoding="utf-8")
        self.assertIn("NAME = 'slime'", Path(ro_snap, "slime", "pkg", "core.py").read_text(encoding="utf-8"))

        ws = create_sparse_cow_workspace(
            ro_snap,
            target_rel_paths=["sglang/pkg/core.py"],
            ws_parent=self.ws_parent,
            real_top_dirs=("slime", "sglang", "Megatron-LM"),
        )
        for root_name in ("slime", "sglang", "Megatron-LM"):
            self.assertTrue(os.path.isdir(os.path.join(ws, root_name)))
            self.assertFalse(os.path.islink(os.path.join(ws, root_name)))
        # Untouched inner subtrees inside real_top_dirs remain O(1) symlinks
        self.assertTrue(os.path.islink(os.path.join(ws, "slime", "pkg")))
        self.assertTrue(os.path.islink(os.path.join(ws, "Megatron-LM", "pkg")))
        # Target file is writable real file
        self.assertFalse(os.path.islink(os.path.join(ws, "sglang", "pkg", "core.py")))
        destroy_workspace(ws)

        # Verify embedded base_files content-hash disambiguation & LRU eviction (max_cached_trees=2)
        small_cache = BaseTreeCache(
            cache_root=os.path.join(self.tmp.name, "lru_cache"),
            ws_parent=self.ws_parent,
            max_cached_trees=2,
        )
        d1, _, _ = small_cache.ensure_ro_base(base_files={"k.py": "V = 1\n"})
        d2, _, _ = small_cache.ensure_ro_base(base_files={"k.py": "V = 2\n"})
        self.assertNotEqual(d1, d2)
        d3, _, _ = small_cache.ensure_ro_base(base_files={"k.py": "V = 3\n"})
        self.assertFalse(os.path.exists(d1))
        self.assertTrue(os.path.isdir(d2))
        self.assertTrue(os.path.isdir(d3))


class TestWarmProbeSlotAndCache(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jit_dir = os.path.join(self.tmp.name, "jit_cache")

    def _run_reload_and_pep420_suite(self, slot: WarmProbeSlot, expect_same_worker_pid: bool) -> None:
        repo = Path(self.tmp.name, f"cand_{'inproc' if expect_same_worker_pid else 'fork'}")
        (repo / "cand_pkg").mkdir(parents=True)
        (repo / "cand_pkg" / "__init__.py").write_text("", encoding="utf-8")
        mod_file = repo / "cand_pkg" / "stateful.py"

        # PEP-420 namespace package WITHOUT __init__.py!
        ns_dir = repo / "pkg_ns"
        ns_dir.mkdir(parents=True)
        ns_sub = ns_dir / "submod.py"

        # Edit 1 (v1)
        mod_file.write_text("COUNTER = [10]\ndef val():\n    COUNTER[0] += 1\n    return COUNTER[0]\n", encoding="utf-8")
        ns_sub.write_text("NS_VAL = 'ns_v1'\n", encoding="utf-8")

        probe_code = (
            "import sys, email.utils, cand_pkg.stateful as st, pkg_ns.submod as ns\n"
            "print(f'RES:{st.val()}:{ns.NS_VAL}:stdlib_in={\"email.utils\" in sys.modules}')\n"
        )
        r1 = slot.run_probe(code=probe_code, repo_dir=str(repo))
        self.assertTrue(r1["ok"], r1)
        self.assertIn("RES:11:ns_v1:stdlib_in=True", r1["stdout"])

        # Edit 2 (syntax_error in candidate module)
        mod_file.write_text("def val(:\n    broken syntax here!!!\n", encoding="utf-8")
        r2 = slot.run_probe(code=probe_code, repo_dir=str(repo))
        self.assertFalse(r2["ok"])
        self.assertIn("SyntaxError", r2["stderr"])

        # Edit 3 (v2 + updated PEP-420 namespace package + newly added sibling under pkg_ns)
        mod_file.write_text("COUNTER = [200]\ndef val():\n    COUNTER[0] += 5\n    return COUNTER[0]\n", encoding="utf-8")
        ns_sub.write_text("NS_VAL = 'ns_v2'\n", encoding="utf-8")
        (ns_dir / "added_sub.py").write_text("EXTRA = 77\n", encoding="utf-8")

        probe_code_v2 = (
            "import sys\n"
            "was_warm = ('email.utils' in sys.modules)\n"
            "import cand_pkg.stateful as st, pkg_ns.submod as ns, pkg_ns.added_sub as ad\n"
            "print(f'RES:{st.val()}:{ns.NS_VAL}:{ad.EXTRA}:stdlib_warm={was_warm}')\n"
        )
        r3 = slot.run_probe(code=probe_code_v2, repo_dir=str(repo))
        self.assertTrue(r3["ok"], r3)
        self.assertIn("RES:205:ns_v2:77:", r3["stdout"])
        if expect_same_worker_pid:
            self.assertEqual(r1["worker_pid"], r2["worker_pid"])
            self.assertEqual(r2["worker_pid"], r3["worker_pid"])
            # Confirm stdlib module imported during r1 stayed warm in sys.modules for r3!
            self.assertIn("stdlib_warm=True", r3["stdout"])

    def test_warm_slot_zygote_fork_and_persistent_worker_modes(self) -> None:
        # 1) CPU Zygote os.fork() mode
        slot_fork = WarmProbeSlot(
            mode="cpu",
            nvme_cache_root=self.jit_dir,
            fork_per_call=True,
            preload_heavy=False,
        )
        self.addCleanup(slot_fork.close)
        self._run_reload_and_pep420_suite(slot_fork, expect_same_worker_pid=False)

        # 2) Persistent in-process worker mode (identical execution model to GPU Warm-CUDA worker!)
        slot_inproc = WarmWorkerSlot(
            mode="cpu",
            nvme_cache_root=self.jit_dir,
            fork_per_call=False,
            preload_heavy=False,
        )
        self.addCleanup(slot_inproc.close)
        self._run_reload_and_pep420_suite(slot_inproc, expect_same_worker_pid=True)

    def test_crash_timeout_autorespawn_and_sha1_cache(self) -> None:
        slot = WarmProbeSlot(
            mode="cpu",
            nvme_cache_root=self.jit_dir,
            fork_per_call=False,
            preload_heavy=False,
            enable_result_cache=True,
        )
        self.addCleanup(slot.close)

        # 1) Timeout auto-respawn
        r_to = slot.run_probe(code="import time\ntime.sleep(5)\n", timeout=1)
        self.assertFalse(r_to["ok"])
        self.assertEqual(r_to["rc"], 124)
        self.assertGreaterEqual(slot.respawns, 1)

        # 2) Hard crash (os._exit) auto-respawn
        prev_respawns = slot.respawns
        r_cr = slot.run_probe(code="import os\nos._exit(42)\n", timeout=5)
        self.assertFalse(r_cr["ok"])
        self.assertGreater(slot.respawns, prev_respawns)

        # 3) Immediate recovery + SHA1 content-addressed cache hit
        repo = Path(self.tmp.name, "cache_repo")
        repo.mkdir()
        (repo / "k.py").write_text("X = 123\n", encoding="utf-8")
        verify_py = Path(self.tmp.name, "verify_k.py")
        verify_py.write_text(
            "import json, k\nprint('VERIFY_RESULT_JSON:' + json.dumps({'score': 1.0, 'passed': True, 'val': k.X}))\n",
            encoding="utf-8",
        )

        res1 = slot.run_probe(script_path=str(verify_py), repo_dir=str(repo), auto_cache=True)
        self.assertTrue(res1["ok"])
        self.assertFalse(res1["result_cache_hit"])
        self.assertEqual(res1["score"], 1.0)

        res2 = slot.run_probe(script_path=str(verify_py), repo_dir=str(repo), auto_cache=True)
        self.assertTrue(res2["ok"])
        self.assertTrue(res2["result_cache_hit"])
        self.assertNotEqual(res2["cache_key"], "")

        # Editing candidate file changes SHA1 -> cache miss and updated evaluation
        (repo / "k.py").write_text("X = 999\n", encoding="utf-8")
        res3 = slot.run_probe(script_path=str(verify_py), repo_dir=str(repo), auto_cache=True)
        self.assertFalse(res3["result_cache_hit"])
        self.assertNotEqual(res3["cache_key"], res2["cache_key"])
        self.assertEqual(res3["verify_json"]["val"], 999)

    def test_nvme_compile_cache_and_g8_reference_timing_dedup(self) -> None:
        cdir = os.path.join(self.tmp.name, "nvme_cc")
        nv = NVMeCompileCache(cdir, apply_to_env=False)
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "CCACHE_DIR", "TORCH_EXTENSIONS_DIR"):
            self.assertTrue(os.path.isdir(nv.env[key]))

        ref_key = nv.make_ref_key(task_id="dmd2", base_sha="abcdef123456", evaluator_sha256="11" * 32, hardware_id="H200")
        compute_calls = 0
        call_lock = threading.Lock()

        def _slow_ref_baseline() -> dict:
            nonlocal compute_calls
            with call_lock:
                compute_calls += 1
            time.sleep(0.08)
            return {"ok": True, "baseline_ms": 14.25}

        # Simulate G=8 concurrent GRPO rollout workers requesting reference baseline at once
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(nv.get_or_compute_ref_timing, ref_key, _slow_ref_baseline) for _ in range(8)]
            results = [f.result() for f in futs]

        self.assertEqual(compute_calls, 1)
        hits = sum(1 for _, hit in results if hit)
        self.assertEqual(hits, 7)
        for payload, _ in results:
            self.assertEqual(payload["baseline_ms"], 14.25)


class TestTwoStageMicroLeaseAndColdGuardrail(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lock_file = os.path.join(self.tmp.name, "gpu_timing.lock")

    def test_stage_a_failure_acquires_zero_gpu_lock_even_when_gpu_locked(self) -> None:
        broken_py = Path(self.tmp.name, "broken_kernel.py")
        broken_py.write_text("def triton_fwd(x:\n    syntax error!\n", encoding="utf-8")

        lease = TwoStageMicroLease(lock_file=self.lock_file)
        # Hold an exclusive flock on self.lock_file in this test to prove Stage A NEVER touches the GPU lock!
        with open(self.lock_file, "a+", encoding="utf-8") as held_fd:
            fcntl.flock(held_fd.fileno(), fcntl.LOCK_EX)
            t0 = time.perf_counter()
            stage_c_called = False

            def _should_never_run() -> dict:
                nonlocal stage_c_called
                stage_c_called = True
                return {"ok": True}

            receipt = lease.run_pipeline(
                syntax_files=[broken_py],
                stage_c_timing=_should_never_run,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failed_stage"], "compile")
        self.assertFalse(receipt["gpu_lock_acquired"])
        self.assertEqual(receipt["gpu_lock_held_ms"], 0.0)
        self.assertEqual(receipt["gpu_lock_wait_ms"], 0.0)
        self.assertFalse(stage_c_called)
        self.assertLess(elapsed_ms, 500.0)

    def test_four_concurrent_workers_parallel_stage_a_serialized_stage_c(self) -> None:
        valid_py = Path(self.tmp.name, "valid_kernel.py")
        valid_py.write_text("def fwd(x):\n    return x * 2\n", encoding="utf-8")

        state_lock = threading.Lock()
        active_a = 0
        max_active_a = 0
        active_c = 0
        max_active_c = 0
        c_windows: list[tuple[float, float]] = []
        barrier_a = threading.Barrier(4, timeout=5.0)

        def _worker_run(idx: int) -> dict:
            nonlocal active_a, max_active_a, active_c, max_active_c
            lease = TwoStageMicroLease(lock_file=self.lock_file, owner=f"w{idx}")

            def _stage_a() -> dict:
                nonlocal active_a, max_active_a
                with state_lock:
                    active_a += 1
                    max_active_a = max(max_active_a, active_a)
                try:
                    # All 4 workers must reach Stage A concurrently (proves 0 lock serialization in Stage A!)
                    barrier_a.wait()
                    return {"ok": True}
                finally:
                    with state_lock:
                        active_a -= 1

            def _stage_b() -> dict:
                time.sleep(0.01)
                return {"ok": True}

            def _stage_c() -> dict:
                nonlocal active_c, max_active_c
                t_enter = time.perf_counter()
                with state_lock:
                    active_c += 1
                    max_active_c = max(max_active_c, active_c)
                try:
                    time.sleep(0.04)
                    return {"ok": True, "worker": idx}
                finally:
                    t_exit = time.perf_counter()
                    with state_lock:
                        c_windows.append((t_enter, t_exit))
                        active_c -= 1

            return lease.run_pipeline(
                syntax_files=[valid_py],
                stage_a_compile=_stage_a,
                stage_b_func=_stage_b,
                stage_c_timing=_stage_c,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(_worker_run, range(4)))

        for r in receipts:
            self.assertTrue(r["ok"], r)
            self.assertTrue(r["gpu_lock_acquired"])
            self.assertGreater(r["gpu_lock_held_ms"], 30.0)

        # Stage A ran all 4 workers simultaneously; Stage C serialized strictly 1-at-a-time!
        self.assertEqual(max_active_a, 4)
        self.assertEqual(max_active_c, 1)
        self.assertEqual(len(c_windows), 4)
        ordered = sorted(c_windows, key=lambda w: w[0])
        for i in range(1, len(ordered)):
            self.assertGreaterEqual(ordered[i][0], ordered[i - 1][1] - 1e-6)

    def test_vram_policy_trainer_drain_and_cold_guardrail(self) -> None:
        # 1) VRAM-aware Stage-B policy
        p_compile = resolve_stage_lease_policy("compile", 1)
        self.assertFalse(p_compile["acquire_gpu"])
        p_shared = resolve_stage_lease_policy("check", 1, vram_budget_gib=32.0, shared_ok=True)
        self.assertTrue(p_shared["shared_subslot"])
        self.assertFalse(p_shared["exclusive"])
        p_heavy = resolve_stage_lease_policy("check", 1, vram_budget_gib=72.0, shared_ok=True)
        self.assertFalse(p_heavy["shared_subslot"])
        self.assertTrue(p_heavy["exclusive"])

        # 2) TrainerDrainCoordinator pauses new Stage-C verifiers during active trainer step
        drain = TrainerDrainCoordinator(state_dir=os.path.join(self.tmp.name, "drain_state"))
        lease = TwoStageMicroLease(lock_file=self.lock_file, trainer_drain=drain)
        events: list[str] = []

        with drain.trainer_active_step():
            def _bg_verify() -> dict:
                def _c() -> dict:
                    events.append("verifier_c")
                    return {"ok": True}
                return lease.run_pipeline(stage_c_timing=_c)

            t = threading.Thread(target=_bg_verify)
            t.start()
            time.sleep(0.05)
            events.append("trainer_done")
        t.join(timeout=5.0)
        self.assertEqual(events, ["trainer_done", "verifier_c"])

        # 3) Cold / Final subprocess guardrail
        with self.assertRaises(TypeError):
            lease.run_cold_isolated(lambda: {"ok": True})  # type: ignore[arg-type]

        sock = os.path.join(self.tmp.name, "warm_test.sock")
        os.environ["RBA_WARM_SOCK_CPU"] = sock
        try:
            daemon = WarmProbeDaemon(mode="cpu", sock_path=sock, preload_heavy=False)
            daemon.start()
            self.assertTrue(daemon.status()["running"])

            cold_receipt = lease.run_cold_isolated(
                [
                    sys.executable,
                    "-c",
                    "import json, os; print(json.dumps({'pid': os.getpid(), 'cold': os.environ.get('RBA_FINAL_COLD')}))",
                ]
            )
            self.assertTrue(cold_receipt["ok"])
            self.assertTrue(cold_receipt["cold_isolated"])
            # Warm daemon must have been automatically stopped before cold execution!
            self.assertFalse(daemon.status()["running"])
            child_info = json.loads(cold_receipt["result"]["stdout"].strip())
            self.assertNotEqual(child_info["pid"], os.getpid())
            self.assertEqual(child_info["cold"], "1")
        finally:
            os.environ.pop("RBA_WARM_SOCK_CPU", None)


class TestCLIEndToEndAndEngineCompat(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _run_cli(self, *args: str, env_extra: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["RBA_SPARSE_COW_CACHE"] = os.path.join(self.tmp.name, "cli_cow_cache")
        env["RBA_SPARSE_COW_WS"] = os.path.join(self.tmp.name, "cli_cow_ws")
        if env_extra:
            env.update(env_extra)
        p = subprocess.run(
            [sys.executable, CLI_BIN, *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        if check and p.returncode != 0:
            raise AssertionError(f"CLI failed ({args}): rc={p.returncode}\nstdout={p.stdout}\nstderr={p.stderr}")
        return p

    def test_cli_env_cow_warm_and_check_subcommands(self) -> None:
        # 1) rba-sandbox env
        cdir = os.path.join(self.tmp.name, "cli_cc")
        env_json = json.loads(self._run_cli("env", "--cache-dir", cdir, "--json").stdout)
        self.assertEqual(env_json["RBA_COMPILE_CACHE_DIR"], os.path.abspath(cdir))
        env_sh = self._run_cli("env", "--cache-dir", cdir).stdout
        self.assertIn("export TRITON_CACHE_DIR=", env_sh)

        # 2) rba-sandbox cow checkout | ensure-writable | diff | destroy
        base_dir = Path(self.tmp.name, "cli_base")
        (base_dir / "mod").mkdir(parents=True)
        (base_dir / "mod" / "a.py").write_text("A = 1\n", encoding="utf-8")
        (base_dir / "mod" / "b.py").write_text("B = 2\n", encoding="utf-8")

        co = json.loads(self._run_cli("cow", "checkout", "--base", str(base_dir), "--writable", "mod/a.py", "--json").stdout)
        ws = co["ws"]
        self.assertTrue(os.path.isdir(ws))
        Path(ws, "mod", "a.py").write_text("A = 10\n", encoding="utf-8")
        self._run_cli("cow", "ensure-writable", "--ws", ws, "mod/b.py")
        Path(ws, "mod", "b.py").write_text("B = 20\n", encoding="utf-8")
        self.assertEqual((base_dir / "mod" / "b.py").read_text(encoding="utf-8"), "B = 2\n")

        diff_out = self._run_cli("cow", "diff", "--ws", ws).stdout
        self.assertIn("+A = 10", diff_out)
        self.assertIn("+B = 20", diff_out)

        # 3) rba-sandbox warm start | status | run | stop
        sock = os.path.join(self.tmp.name, "cli_warm.sock")
        self._run_cli("warm", "start", "--mode", "cpu", "--socket", sock, "--no-preload-heavy")
        try:
            st = json.loads(self._run_cli("warm", "status", "--mode", "cpu", "--socket", sock, "--json").stdout)
            self.assertTrue(st["running"])

            run_res = json.loads(
                self._run_cli(
                    "warm",
                    "run",
                    "--mode",
                    "cpu",
                    "--socket",
                    sock,
                    "--no-preload-heavy",
                    "--tree",
                    ws,
                    "--auto-cache",
                    "--code",
                    "import mod.a, mod.b; print(mod.a.A + mod.b.B)",
                    "--json",
                ).stdout
            )
            self.assertTrue(run_res["ok"])
            self.assertEqual(run_res["stdout"].strip(), "30")
        finally:
            self._run_cli("warm", "stop", "--mode", "cpu", "--socket", sock)
        self.assertFalse(os.path.exists(sock))

        self._run_cli("cow", "destroy", "--ws", ws)
        self.assertFalse(os.path.exists(ws))

        # 4) rba-sandbox check (compile failure -> 0 GPU lock; cold --final -> isolated)
        bad_py = Path(self.tmp.name, "bad.py")
        bad_py.write_text("def broken(:\n", encoding="utf-8")
        lock_p = os.path.join(self.tmp.name, "cli.lock")
        chk_fail = self._run_cli(
            "check",
            "--stage",
            "auto",
            "--lock-file",
            lock_p,
            "--syntax-file",
            str(bad_py),
            "--timing-cmd",
            f"{sys.executable} -c 'print(123)'",
            "--json",
            check=False,
        )
        self.assertNotEqual(chk_fail.returncode, 0)
        fail_obj = json.loads(chk_fail.stdout)
        self.assertFalse(fail_obj["gpu_lock_acquired"])
        self.assertEqual(fail_obj["failed_stage"], "compile")

        chk_cold = json.loads(
            self._run_cli(
                "check",
                "--final",
                "--lock-file",
                lock_p,
                "--json",
                "--",
                sys.executable,
                "-c",
                "import os; assert os.environ.get('RBA_FINAL_COLD') == '1'; print('COLD_OK')",
            ).stdout
        )
        self.assertTrue(chk_cold["ok"])
        self.assertTrue(chk_cold["cold_isolated"])
        self.assertIn("COLD_OK", chk_cold["result"]["stdout"])

    def test_fast_sandbox_engine_drop_in_compat(self) -> None:
        with FastSandboxEngine(
            mode="cpu",
            base_cache_root=os.path.join(self.tmp.name, "eng_base"),
            nvme_cache_root=os.path.join(self.tmp.name, "eng_nvme"),
            preload_heavy=False,
        ) as eng:
            ws, mode, hit, _ = eng.checkout_cow(
                repo="",
                base_sha="",
                target_rel_paths=["sol.py"],
                base_files={"sol.py": "ANS = 6 * 7\n"},
            )
            self.assertEqual(mode, "embedded_base_files")
            self.assertFalse(hit)

            vpy = Path(self.tmp.name, "verify_sol.py")
            vpy.write_text(
                "import json, sol\nprint('VERIFY_RESULT_JSON:' + json.dumps({'score': 1.0 if sol.ANS == 42 else 0.0, 'passed': sol.ANS == 42}))\n",
                encoding="utf-8",
            )
            r1 = eng.verify_workspace(str(vpy), ws, cache_key="k42")
            self.assertTrue(r1["passed"])
            self.assertFalse(r1["result_cache_hit"])

            r2 = eng.verify_workspace(str(vpy), ws, cache_key="k42")
            self.assertTrue(r2["passed"])
            self.assertTrue(r2["result_cache_hit"])
            eng.destroy_workspace(ws)

    def test_verify_case_fast_cow_and_final_flags(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        try:
            import test_verify_case
            import verify_case
        finally:
            if str(REPO_ROOT / "scripts") in sys.path:
                sys.path.remove(str(REPO_ROOT / "scripts"))

        case = test_verify_case.Case(self.tmp.name)
        out_fast_json = Path(self.tmp.name, "fast.json")
        out_fast_md = Path(self.tmp.name, "fast.md")
        out_final_json = Path(self.tmp.name, "final.json")
        out_final_md = Path(self.tmp.name, "final.md")

        with mock.patch("sys.stdout"):
            verify_case.main(
                [
                    "--repo",
                    str(case.repo),
                    "--fast-cow",
                    "--compile-cache-dir",
                    os.path.join(self.tmp.name, "vc_cc"),
                    "--out-json",
                    str(out_fast_json),
                    "--out-md",
                    str(out_fast_md),
                ]
            )
            verify_case.main(
                [
                    "--repo",
                    str(case.repo),
                    "--final",
                    "--fast-cow",
                    "--out-json",
                    str(out_final_json),
                    "--out-md",
                    str(out_final_md),
                ]
            )
        fast_rep = json.loads(out_fast_json.read_text(encoding="utf-8"))
        final_rep = json.loads(out_final_json.read_text(encoding="utf-8"))
        self.assertEqual(
            {r["check"]: r["status"] for r in fast_rep["rows"]},
            {r["check"]: r["status"] for r in final_rep["rows"]},
        )
        self.assertEqual(fast_rep["counts"]["MISMATCH"], 0)

    def test_goal_sandbox_sh_inner_loop_and_final_cold_isolation(self) -> None:
        work = Path(self.tmp.name, "goal_work")
        local = Path(self.tmp.name, "goal_local")
        ws = work / "demo" / "ws"
        (ws / "task").mkdir(parents=True)
        sandbox_sh = str(REPO_ROOT / "goal" / "sandbox" / "sandbox.sh")

        base_env = dict(os.environ)
        base_env["WORK"] = str(work)
        base_env["LOCAL"] = str(local)
        base_env["SANDBOX_MODE"] = "direct"
        for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "RBA_COMPILE_CACHE_DIR", "RBA_FINAL_COLD"):
            base_env.pop(k, None)

        # 1) Normal inner-loop sandbox session: compile caches exported, rba-sandbox & warm probe work
        p_inner = subprocess.run(
            [
                "bash",
                sandbox_sh,
                "demo",
                "0",
                "bash",
                "-c",
                "rba-sandbox warm start --mode cpu --no-preload-heavy >/dev/null && "
                "python3 -c 'import json, os, rba_fast_sandbox as f; "
                "print(json.dumps({\"triton\": os.environ.get(\"TRITON_CACHE_DIR\", \"\"), "
                "\"cold\": os.environ.get(\"RBA_FINAL_COLD\", \"\"), "
                "\"warm_running\": f.WarmProbeDaemon(\"cpu\").status().get(\"running\", False)}))'",
            ],
            capture_output=True,
            text=True,
            env=base_env,
            timeout=30,
        )
        self.assertEqual(p_inner.returncode, 0, p_inner.stderr)
        inner_state = json.loads(p_inner.stdout.strip().splitlines()[-1])
        self.assertTrue(inner_state["triton"].endswith("/compile-cache/triton"))
        self.assertEqual(inner_state["cold"], "")
        self.assertTrue(inner_state["warm_running"])
        self.assertTrue((local / "tmp" / "rba-warm-cpu.sock").exists())

        # 2) judge.sh cold final evaluation (ws/task/final-evaluation present):
        #    automatically shuts down the warm daemon and sets RBA_FINAL_COLD=1 without shared cache!
        (ws / "task" / "final-evaluation").write_text("1\n", encoding="utf-8")
        p_final = subprocess.run(
            [
                "bash",
                sandbox_sh,
                "demo",
                "0",
                "python3",
                "-c",
                "import json, os; print(json.dumps({'triton': os.environ.get('TRITON_CACHE_DIR', ''), 'cold': os.environ.get('RBA_FINAL_COLD', '')}))",
            ],
            capture_output=True,
            text=True,
            env=base_env,
            timeout=30,
        )
        self.assertEqual(p_final.returncode, 0, p_final.stderr)
        final_state = json.loads(p_final.stdout.strip().splitlines()[-1])
        self.assertEqual(final_state["cold"], "1")
        self.assertEqual(final_state["triton"], "")
        self.assertFalse((local / "tmp" / "rba-warm-cpu.sock").exists())


if __name__ == "__main__":
    unittest.main()
