"""Startup preparation for researchboost/flux2_opd (runs as root before agent starts).

Follows ResearchBoost-Agent/bench protocol:
  1. Verifies hardware (2 x Hopper cc 9.x GPUs, >= 75 GiB each) and Unix-socket support under /tmp.
  2. Verifies all 19 pinned offline asset files (16 FLUX.2-klein-base-4B files + 3 disjoint
     prompt splits) against /opt/researchboost/assets/manifest.json (exact bytes + SHA-256).
  3. Stamps reference_commit into bench/bench.json.
  4. Restores matching hardware preparation pack from $ASSETS/pack/ws2 or
     /opt/researchboost/prep-pack/ws2 if present and verified; otherwise runs full prep:
       - Reference deterministic record (2 passes) -> checks SHA-256 + witness bitwise repeatability.
       - Exports frozen step-0 OPD rollout/teacher fixture + records reference fixture train digests.
       - Measures 3 reference timing runs -> freezes task/timing_ref.json.
       - Freezes input digests into task/formulation.json.
       - Verifies unchanged reference quick/skip-timing PASS and --final UNAVAILABLE/no_benefit.
       - Runs fast acceptance controls suite (unless RESEARCHBOOST_SKIP_CONTROLS=1).
  5. Cleans all temporary files under /tmp (including the root-owned GPU lock file) before
     handing off to unprivileged user `agent`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_pack  # noqa: E402

WS = Path("/opt/researchboost/ws")
BENCH_JSON = WS / "bench/bench.json"
BENCH_PY = WS / "bench/bench.py"
ORACLE_PY = WS / "bench/oracle_audit.py"
CONTROLS_PY = WS / "bench/controls.py"
REF_TREE = WS / "targets/reference"
PY = sys.executable
TASK_NAME = "flux2_opd"
PREP_VERSION = 1
STARTED = time.time()

# Exact 19 pinned offline asset files (bytes, sha256) for
# black-forest-labs/FLUX.2-klein-base-4B @ a3b4f4849157f664bdbc776fd7453c2783562f4d
# plus the 3 disjoint open-domain prompt splits.
PINNED_MODEL_FILES: dict[str, tuple[int, str]] = {
    "flux2/LICENSE.md": (9584, "ca02bc51900ab07789d1b70283329e7137f5af98f5161c23a1c81fc38a4af1fe"),
    "flux2/model_index.json": (422, "de1fef01845f0af3e1e2f2581cd5e86f2dfa4a4776f7f0b26b4c77feac4ee70f"),
    "flux2/text_encoder/config.json": (1536, "214b4c29a0d975e9fddf9994a5673f22cb2c4c5750352f9227c2c3251ebeab40"),
    "flux2/text_encoder/generation_config.json": (214, "4347b1aeed2b2b78bc059920a0b7f5fec71482e1344952b76d7665d638d71f13"),
    "flux2/text_encoder/model-00001-of-00002.safetensors": (4967215360, "8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea"),
    "flux2/text_encoder/model-00002-of-00002.safetensors": (3077766632, "82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07"),
    "flux2/text_encoder/model.safetensors.index.json": (32855, "06b3d5319b6d76d1a4a2433419180016cfd54ed62d086a5e6567a809f8c82634"),
    "flux2/tokenizer/added_tokens.json": (707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
    "flux2/tokenizer/chat_template.jinja": (4168, "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"),
    "flux2/tokenizer/merges.txt": (1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
    "flux2/tokenizer/special_tokens_map.json": (613, "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"),
    "flux2/tokenizer/tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "flux2/tokenizer/tokenizer_config.json": (5404, "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0"),
    "flux2/tokenizer/vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "flux2/transformer/config.json": (531, "c8a88c1433f24e52c01f46766c9f519e76d91d1c00bfb43fe0db2e4ed3c84d70"),
    "flux2/transformer/diffusion_pytorch_model.safetensors": (7751109744, "e109674697ffa1a3983126e32512f5428a9442bd8df59f9c95566ee90a473bb6"),
    "prompts/record_prompts.json": (3725, "d037c16de94e41212b3915dade816270d369b0d8129c7b0690d0aa5e9931ddfb"),
    "prompts/smoke_prompts.json": (1331, "73fe6b8944c62fa3173147be30e6af26e91cd766c97be3d7ab533312653ddeed"),
    "prompts/timing_prompts.json": (9428, "b25b07e22ac17bbfffc8c270ff4e2df88c3f9306b5b84d7a27c579ba6e09d81f"),
}
EXPECTED_PROMPT_SPLITS: dict[str, tuple[int, int, tuple[int, int]]] = {
    # filename: (start_prompt_idx, count, even_hw) — odd_hw is always (512, 768)
    "prompts/record_prompts.json": (0, 16, (1024, 1024)),
    "prompts/timing_prompts.json": (16, 40, (1024, 1024)),
    "prompts/smoke_prompts.json": (56, 8, (512, 512)),
}
ALLOWED_PACK_FILES: frozenset[str] = frozenset(
    {
        "bench/records/ref/run_summary.json",
        "bench/records/ref/witness_step0_rank0.pt",
        "bench/records/ref/witness_step0_rank1.pt",
        "bench/records/ref/witness_step1_rank0.pt",
        "bench/records/ref/witness_step1_rank1.pt",
        "bench/records/fixture_ref/run_summary.json",
        "bench/records/fixture_ref/witness_step0_rank0.pt",
        "bench/records/fixture_ref/witness_step0_rank1.pt",
        "task/fixture/fixture_manifest.json",
        "task/fixture/fixture_step0_rank0.pt",
        "task/fixture/fixture_step0_rank1.pt",
        "task/formulation.json",
        "task/timing_ref.json",
    }
)


def log(msg: str) -> None:
    print(f"[bootstrap {time.strftime('%H:%M:%S')} +{time.time() - STARTED:.0f}s] {msg}", flush=True)


def run_py(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [PY, *args]
    log("run: " + " ".join(cmd))
    return subprocess.run(cmd, cwd=str(WS), check=check)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_scratch_unix_socket(directory: str = "/tmp") -> None:
    holder = tempfile.mkdtemp(prefix="rb-sock-", dir=directory)
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.bind(os.path.join(holder, "s"))
    except OSError as exc:
        raise RuntimeError(f"Scratch dir {directory} does not support Unix sockets: {exc}") from exc
    finally:
        sock.close()
        shutil.rmtree(holder, ignore_errors=True)


def check_hardware(cfg: dict) -> list[dict]:
    code = (
        "import json, torch\n"
        "out = []\n"
        "for i in range(torch.cuda.device_count()):\n"
        "    p = torch.cuda.get_device_properties(i)\n"
        "    out.append({'index': i, 'name': p.name, 'cc': [p.major, p.minor], 'mem_gib': round(p.total_memory / (1024**3), 2)})\n"
        "print(json.dumps(out))\n"
    )
    gpus = json.loads(subprocess.check_output([PY, "-c", code], text=True))
    want_n = int(cfg["world_size"])
    want_cc = int(cfg.get("required_gpu_cc_major", 9))
    min_mem = float(cfg.get("min_gpu_mem_gib", 75.0))
    if len(gpus) != want_n:
        raise RuntimeError(f"Expected {want_n} GPUs, found {len(gpus)}: {gpus}")
    for g in gpus:
        if g["cc"][0] != want_cc:
            raise RuntimeError(f"GPU {g['index']} ({g['name']}) has cc {g['cc']}, expected major {want_cc} (Hopper)")
        if g["mem_gib"] < min_mem:
            raise RuntimeError(f"GPU {g['index']} ({g['name']}) has {g['mem_gib']} GiB < {min_mem} GiB")
    log(f"hardware ok: {gpus}")
    return gpus


def check_assets(assets_root: Path) -> str:
    manifest_p = assets_root / "manifest.json"
    if not manifest_p.is_file():
        raise RuntimeError(
            f"Missing {manifest_p}. Run prepare_flux2_opd_assets.py before starting a trial."
        )
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("schema") != "researchboost-flux2-opd-assets@1":
        raise RuntimeError(f"Unexpected asset manifest schema: {manifest.get('schema')!r}")
    files_list = manifest.get("files")
    if not isinstance(files_list, list) or not files_list:
        raise RuntimeError("Empty or invalid files list in assets manifest.json")
    by_path: dict[str, dict] = {}
    for entry in files_list:
        rel = entry.get("path")
        if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise RuntimeError(f"Unsafe path in assets manifest.json: {rel!r}")
        if rel in by_path:
            raise RuntimeError(f"Duplicate path in assets manifest.json: {rel!r}")
        by_path[rel] = entry
    expected_paths = set(PINNED_MODEL_FILES.keys()) | set(EXPECTED_PROMPT_SPLITS.keys())
    if set(by_path.keys()) != expected_paths:
        missing = sorted(expected_paths - set(by_path.keys()))
        extra = sorted(set(by_path.keys()) - expected_paths)
        raise RuntimeError(f"Assets manifest.json path mismatch: missing={missing}, extra={extra}")
    for rel, entry in sorted(by_path.items()):
        p = assets_root / rel
        if not p.is_file() or p.is_symlink():
            raise RuntimeError(f"Missing or symlinked asset listed in manifest: {rel}")
        want_sz = int(entry["bytes"])
        got_sz = p.stat().st_size
        if got_sz != want_sz:
            raise RuntimeError(f"Corrupt asset {rel}: bytes {got_sz} != {want_sz}")
        want_sha = str(entry["sha256"])
        got_sha = sha256_file(p)
        if got_sha != want_sha:
            raise RuntimeError(f"Corrupt asset {rel}: sha256 {got_sha} != {want_sha}")
        if rel in PINNED_MODEL_FILES:
            pin_sz, pin_sha = PINNED_MODEL_FILES[rel]
            if got_sz != pin_sz:
                raise RuntimeError(f"Pinned size mismatch for {rel}: got {got_sz} != {pin_sz}")
            if pin_sha is not None and got_sha != pin_sha:
                raise RuntimeError(f"Pinned LFS SHA-256 mismatch for {rel}: got {got_sha} != {pin_sha}")
    # Confirm exact split sizes, ID ranges, alternating resolutions, and global caption uniqueness.
    seen_ids: set[int] = set()
    seen_texts: set[str] = set()
    for split_rel, (start_id, want_count, even_hw) in EXPECTED_PROMPT_SPLITS.items():
        rows = json.loads((assets_root / split_rel).read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) != want_count:
            raise RuntimeError(f"{split_rel}: expected {want_count} prompts, got {len(rows) if isinstance(rows, list) else type(rows).__name__}")
        for pos, row in enumerate(rows):
            pid = int(row["prompt_idx"])
            want_pid = start_id + pos
            if pid != want_pid:
                raise RuntimeError(f"{split_rel}[{pos}]: prompt_idx={pid} != {want_pid}")
            want_hw = even_hw if (pos % 2 == 0) else (512, 768)
            got_hw = (int(row["height"]), int(row["width"]))
            if got_hw != want_hw:
                raise RuntimeError(f"{split_rel}[{pos}]: resolution {got_hw} != {want_hw}")
            txt = str(row["prompt"]).strip()
            if not txt:
                raise RuntimeError(f"{split_rel}[{pos}]: empty prompt text")
            if pid in seen_ids or txt in seen_texts:
                raise RuntimeError(f"Duplicate prompt detected across splits in {split_rel}: prompt_idx={pid}")
            seen_ids.add(pid)
            seen_texts.add(txt)
    m_sha = sha256_file(manifest_p)
    log(f"assets verified ({len(by_path)} files, {len(seen_texts)} unique prompts, manifest sha256={m_sha[:12]}...)")
    return m_sha


def _clear_restored_artifacts() -> None:
    for rel_dir in ("bench/records/ref", "bench/records/fixture_ref", "task/fixture"):
        p = WS / rel_dir
        if p.is_symlink():
            p.unlink(missing_ok=True)
        elif p.exists():
            shutil.rmtree(p, ignore_errors=True)
    for rel_file in ("task/formulation.json", "task/timing_ref.json"):
        (WS / rel_file).unlink(missing_ok=True)


def _clean_tmp() -> None:
    for entry in Path("/tmp").iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
    os.chown("/tmp", 0, 0)
    os.chmod("/tmp", 0o1777)


def stamp_reference_commit() -> dict:
    ref_commit = Path("/opt/researchboost/reference-commit.txt").read_text(encoding="utf-8").strip()
    cfg = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    if cfg.get("reference_commit") != ref_commit:
        cfg["reference_commit"] = ref_commit
        BENCH_JSON.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def main() -> None:
    check_scratch_unix_socket("/tmp")
    cfg = stamp_reference_commit()
    gpus = check_hardware(cfg)
    assets_root = Path(os.environ.get("ASSETS", "/opt/researchboost/assets"))
    manifest_sha = check_assets(assets_root)

    smoke = os.environ.get("RESEARCHBOOST_SMOKE", "").strip() in ("1", "true", "yes")
    skip_controls = os.environ.get("RESEARCHBOOST_SKIP_CONTROLS", "").strip() in ("1", "true", "yes")
    trust_pack = os.environ.get("RESEARCHBOOST_PREP_TRUST_PACK", "").strip() in ("1", "true", "yes")
    world_size = int(cfg["world_size"])
    (WS / "task").mkdir(parents=True, exist_ok=True)
    (WS / "bench/records").mkdir(parents=True, exist_ok=True)
    (WS / "runs/bootstrap").mkdir(parents=True, exist_ok=True)

    if smoke:
        log("RESEARCHBOOST_SMOKE=1: running lightweight 1-step smoke preparation")
        smoke_json = str(assets_root / "prompts/smoke_prompts.json")
        run_py(
            str(BENCH_PY), "make-record",
            "--tree", str(REF_TREE),
            "--out", str(WS / "bench/records/ref"),
            "--steps", str(cfg["record"]["smoke_num_steps"]),
            "--data-json", smoke_json,
        )
        run_py(str(BENCH_PY), "freeze-inputs")
        ready = {
            "task": cfg["task"],
            "mode": "smoke",
            "prep_version": PREP_VERSION,
            "world_size": world_size,
            "gpus": gpus,
            "assets_manifest_sha256": manifest_sha,
            "reference_commit": cfg["reference_commit"],
            "elapsed_sec": round(time.time() - STARTED, 2),
        }
        (WS / "task/ready.json").write_text(json.dumps(ready, indent=2) + "\n", encoding="utf-8")
        q_out = Path("/tmp/rb_bootstrap/ref_quick")
        shutil.rmtree(q_out, ignore_errors=True)
        proc = run_py(
            str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(q_out), "--quick", check=False
        )
        chk = json.loads((q_out / "check.json").read_text(encoding="utf-8"))
        (WS / "runs/bootstrap/ref_quick").mkdir(parents=True, exist_ok=True)
        shutil.copy2(q_out / "check.json", WS / "runs/bootstrap/ref_quick/check.json")
        _clean_tmp()
        if proc.returncode != 0 or chk.get("status") != "PASS":
            raise RuntimeError(f"Smoke reference quick check failed: {chk}")
        log(f"smoke preparation finished in {time.time() - STARTED:.1f}s (tier={chk['correctness'].get('measured_tier')})")
        return

    shipped_manifest = prep_pack.manifest(WS, skip=("runs", "task"))
    ws_hash = prep_pack.workspace_hash(shipped_manifest)
    pkg_hash = sha256_file(Path("/opt/researchboost/installed-packages.txt"))
    def _assert_no_symlink_under(root: Path, rel: Path, *, expect_file: bool = True) -> os.stat_result:
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise RuntimeError(f"Disallowed relative path beneath {root}: {rel!r}")
        if root.is_symlink():
            raise RuntimeError(f"Refusing symlinked trusted root: {root}")
        cur = root
        last_st: os.stat_result | None = None
        for idx, part in enumerate(rel.parts):
            cur = cur / part
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"Refusing symlinked component in prep-pack: {cur}")
            if idx < len(rel.parts) - 1 and not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"Expected directory component in prep-pack: {cur}")
            last_st = st
        assert last_st is not None
        if expect_file and not stat.S_ISREG(last_st.st_mode):
            raise RuntimeError(f"Prep-pack source is not a regular file: {cur}")
        return last_st

    def _read_json_nofollow(root: Path, rel: Path) -> Any:
        _assert_no_symlink_under(root, rel, expect_file=True)
        fd = os.open(root / rel, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"Prep-pack JSON is not a regular file: {root / rel}")
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                return json.load(fh)
        finally:
            if fd >= 0:
                os.close(fd)

    pack_base = None
    pack_root = None
    pack_meta: dict | str = "no pack found"
    for candidate_packs in (assets_root / "pack", Path("/opt/researchboost/prep-pack")):
        pr, pm = prep_pack.find(TASK_NAME, world_size, ws_hash, PREP_VERSION, packs=candidate_packs)
        if pr is not None:
            pack_base, pack_root, pack_meta = candidate_packs, pr, pm
            break
        pack_meta = f"{pm}"

    used_pack = False
    bitwise_repeat = None
    if pack_root is not None and pack_base is not None and isinstance(pack_meta, dict):
        rel_pack = pack_root.relative_to(pack_base)
        if rel_pack.parts:
            _assert_no_symlink_under(pack_base, rel_pack, expect_file=False)
        elif pack_base.is_symlink():
            raise RuntimeError(f"Refusing symlinked prep-pack root: {pack_base}")
        pack_meta_checked = _read_json_nofollow(pack_root, Path(prep_pack.PACK))
        if pack_meta_checked != pack_meta:
            raise RuntimeError("Prep-pack pack.json changed or was symlinked during discovery")
        gpu_names = [g["name"] for g in gpus]
        if (
            pack_meta.get("packages_sha256") == pkg_hash
            and pack_meta.get("gpu_names") == gpu_names
            and pack_meta.get("assets_manifest_sha256") == manifest_sha
            and pack_meta.get("reference_commit") == cfg["reference_commit"]
        ):
            log(f"matching prep-pack found at {pack_root}; verifying & restoring...")
            # Inspect every path component, file type, and mode beneath pack_root BEFORE hashing payloads.
            raw_pman = _read_json_nofollow(pack_root, Path(prep_pack.MANIFEST))
            if not isinstance(raw_pman, dict) or set(raw_pman.keys()) != ALLOWED_PACK_FILES:
                raise RuntimeError(
                    f"Prep-pack manifest file set does not match exact allowlist: got {sorted(raw_pman.keys()) if isinstance(raw_pman, dict) else type(raw_pman).__name__}"
                )
            for rel, want in raw_pman.items():
                rp = Path(rel)
                if rp.is_absolute() or ".." in rp.parts or not isinstance(want, dict):
                    raise RuntimeError(f"Disallowed entry in prep-pack manifest: {rel!r}")
                lst = _assert_no_symlink_under(pack_root, Path("files") / rp, expect_file=True)
                mode = int(want.get("mode", 0o644))
                if (mode & 0o7111) != 0 or (lst.st_mode & 0o7111) != 0:
                    raise RuntimeError(f"Refusing executable/special mode in prep-pack for {rel!r}")
            pack_files = prep_pack.verify(pack_root)
            _clear_restored_artifacts()
            for rel in sorted(pack_files.keys()):
                _assert_no_symlink_under(pack_root, Path("files") / Path(rel), expect_file=True)
                src = pack_root / "files" / rel
                dst = WS / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst, follow_symlinks=False)
                os.chown(dst, 0, 0)
                os.chmod(dst, 0o644)
            if trust_pack and (WS / "task/timing_ref.json").is_file():
                log("RESEARCHBOOST_PREP_TRUST_PACK=1: verifying frozen inputs + record & fixture check against pack")
                run_py(str(BENCH_PY), "verify-inputs")
            else:
                run_py(str(BENCH_PY), "freeze-inputs")
            q_out = Path("/tmp/rb_bootstrap/pack_verify")
            shutil.rmtree(q_out, ignore_errors=True)
            pack_claims_bw = bool(pack_meta.get("reference_bitwise_repeatable"))
            chk_cmd = [str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(q_out), "--skip-timing"]
            if not pack_claims_bw:
                chk_cmd.append("--n1")
            proc = run_py(*chk_cmd, check=False)
            chk = json.loads((q_out / "check.json").read_text(encoding="utf-8"))
            (WS / "runs/bootstrap/pack_verify").mkdir(parents=True, exist_ok=True)
            shutil.copy2(q_out / "check.json", WS / "runs/bootstrap/pack_verify/check.json")
            shutil.rmtree(q_out, ignore_errors=True)
            got_tier = (chk.get("correctness") or {}).get("measured_tier")
            fix_bw = bool(((chk.get("correctness") or {}).get("fixture_audit") or {}).get("bitwise"))
            bw_ok = (not pack_claims_bw) or (got_tier == "N0" and fix_bw)
            if (
                proc.returncode == 0
                and chk.get("status") == "PASS"
                and ((chk.get("correctness") or {}).get("fixture_audit") or {}).get("passed") is True
                and bw_ok
            ):
                if not trust_pack:
                    log("pack record+fixture passed; measuring local timing reference baseline")
                    run_py(str(BENCH_PY), "freeze-timing", "--out", str(WS / "task/timing"))
                used_pack = True
                bitwise_repeat = bool(pack_claims_bw and got_tier == "N0" and fix_bw)
            else:
                log(f"pack verification failed (status={chk.get('status')}, tier={got_tier}, claims_bw={pack_claims_bw}); cleaning restored files and falling back to full prep")
                _clear_restored_artifacts()
        else:
            log(f"prep-pack at {pack_root} skipped due to hardware/package/asset mismatch")
    else:
        log(f"no prep-pack used: {pack_meta}")

    controls_info = None
    if not used_pack:
        rec_steps = int(cfg["record"]["num_steps"])
        _clear_restored_artifacts()
        ref1 = WS / "bench/records/ref"
        ref2 = Path("/tmp/prep_ref_record_2")
        shutil.rmtree(ref1, ignore_errors=True)
        shutil.rmtree(ref2, ignore_errors=True)

        log("1/6 recording deterministic reference (pass 1) + exporting frozen rollout fixture")
        run_py(
            str(BENCH_PY), "make-record",
            "--tree", str(REF_TREE),
            "--out", str(ref1),
            "--steps", str(rec_steps),
            "--fixture-out", str(WS / "task/fixture"),
        )
        log("2/6 recording deterministic reference (pass 2) to check bitwise repeatability")
        run_py(
            str(BENCH_PY), "make-record",
            "--tree", str(REF_TREE),
            "--out", str(ref2),
            "--steps", str(rec_steps),
        )
        bw_json = WS / "runs/bootstrap/bitwise_repeat.json"
        run_py(
            str(ORACLE_PY),
            "--bench-json", str(BENCH_JSON),
            "--mode", "bitwise",
            "--digest-only",
            "--run-dir", str(ref2),
            "--ref-dir", str(ref1),
            "--steps", ",".join(str(i) for i in range(rec_steps)),
            "--out", str(bw_json),
        )
        bw_res = json.loads(bw_json.read_text(encoding="utf-8"))
        bitwise_repeat = bool(bw_res.get("bitwise"))
        log(f"reference bitwise repeatability: {bw_res}")
        shutil.rmtree(ref2, ignore_errors=True)

        log("3/6 recording reference training digests on frozen rollout fixture")
        fix_ref = WS / "bench/records/fixture_ref"
        shutil.rmtree(fix_ref, ignore_errors=True)
        run_py(
            str(BENCH_PY), "make-fixture-ref",
            "--fixture-dir", str(WS / "task/fixture"),
            "--out", str(fix_ref),
        )

        log("4/6 freezing reference timing baseline (3 runs)")
        run_py(str(BENCH_PY), "freeze-timing", "--out", str(WS / "task/timing"))

        log("5/6 freezing formulation inputs & verifying unchanged reference (skip-timing + final)")
        run_py(str(BENCH_PY), "freeze-inputs")

        q_out = Path("/tmp/rb_bootstrap/ref_quick")
        shutil.rmtree(q_out, ignore_errors=True)
        proc_q = run_py(str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(q_out), "--skip-timing", check=False)
        chk_q = json.loads((q_out / "check.json").read_text(encoding="utf-8"))
        (WS / "runs/bootstrap/ref_quick").mkdir(parents=True, exist_ok=True)
        shutil.copy2(q_out / "check.json", WS / "runs/bootstrap/ref_quick/check.json")
        shutil.rmtree(q_out, ignore_errors=True)
        if proc_q.returncode != 0 or chk_q.get("status") != "PASS":
            raise RuntimeError(f"Unchanged reference correctness check failed: {chk_q}")
        log(f"reference correctness check PASSED (tier={chk_q['correctness'].get('measured_tier')})")

        f_out = Path("/tmp/rb_bootstrap/ref_final")
        for attempt in range(1, 4):
            shutil.rmtree(f_out, ignore_errors=True)
            run_py(str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(f_out), "--final", check=False)
            chk_f = json.loads((f_out / "check.json").read_text(encoding="utf-8"))
            (WS / "runs/bootstrap/ref_final").mkdir(parents=True, exist_ok=True)
            shutil.copy2(f_out / "check.json", WS / "runs/bootstrap/ref_final/check.json")
            shutil.rmtree(f_out, ignore_errors=True)
            if chk_f.get("status") == "INVALID" and attempt < 3:
                log(f"reference --final returned INVALID (attempt {attempt}); retrying")
                time.sleep(5)
                continue
            if chk_f.get("status") != "UNAVAILABLE" or (chk_f.get("correctness") or {}).get("verdict") != "no_benefit":
                raise RuntimeError(f"Expected unchanged reference --final UNAVAILABLE/no_benefit, got: {chk_f}")
            log(f"reference --final confirmed UNAVAILABLE/no_benefit (speedup={chk_f['performance'].get('speedup'):.5f})")
            break

        if not skip_controls:
            log("6/6 running fast acceptance controls suite")
            c_out = Path("/tmp/rb_bootstrap/controls")
            shutil.rmtree(c_out, ignore_errors=True)
            run_py(str(CONTROLS_PY), "--out", str(c_out), "--fast")
            (WS / "runs/bootstrap/controls").mkdir(parents=True, exist_ok=True)
            shutil.copy2(c_out / "controls_summary.json", WS / "runs/bootstrap/controls/controls_summary.json")
            controls_info = json.loads((c_out / "controls_summary.json").read_text(encoding="utf-8"))
            shutil.rmtree(c_out, ignore_errors=True)
        else:
            log("6/6 RESEARCHBOOST_SKIP_CONTROLS=1: skipping startup controls")

    driver_ver = ""
    gpu_topo = ""
    try:
        driver_ver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0].strip()
        gpu_topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True).strip()
    except Exception:
        pass
    tref = json.loads((WS / "task/timing_ref.json").read_text(encoding="utf-8"))
    ready = {
        "task": cfg["task"],
        "mode": "pack-match" if used_pack else "full",
        "prep_version": PREP_VERSION,
        "world_size": world_size,
        "workspace_hash": ws_hash,
        "packages_sha256": pkg_hash,
        "assets_manifest_sha256": manifest_sha,
        "reference_commit": cfg["reference_commit"],
        "upstream_commit": cfg["upstream_commit"],
        "gpus": gpus,
        "driver_version": driver_ver,
        "gpu_topology_summary": gpu_topo.splitlines()[:4] if gpu_topo else [],
        "reference_bitwise_repeatable": bool(bitwise_repeat),
        "allow_n0_fast_path": bool(bitwise_repeat),
        "timing_mean_windows_sec": tref["mean_windows_sec"],
        "timing_spread": tref["spread"],
        "timing_spread_flag": tref["spread_flag"],
        "controls_ran": controls_info is not None,
        "controls_all_ok": bool(controls_info.get("all_ok")) if controls_info is not None else None,
        "elapsed_sec": round(time.time() - STARTED, 2),
    }
    (WS / "task/ready.json").write_text(json.dumps(ready, indent=2) + "\n", encoding="utf-8")
    _clean_tmp()
    log(f"preparation ready (mode={ready['mode']}, elapsed={ready['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
