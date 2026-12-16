"""Startup preparation for researchboost/lingbot_video_moe (runs as root before agent starts).

Follows ResearchBoost-Agent/bench protocol:
  1. Verifies hardware (2 x Hopper cc 9.x GPUs, >= 75 GiB each) and Unix-socket support under /tmp.
  2. Verifies all 26 pinned offline asset files (18 Robbyant/lingbot-video-moe-30b-a3b files +
     8 disjoint frozen multi-resolution video latent/text split files) against
     /opt/researchboost/assets/manifest.json (exact bytes + SHA-256).
  3. Stamps reference_commit into bench/bench.json.
  4. Restores matching hardware preparation pack from $ASSETS/pack/ws2 or
     /opt/researchboost/prep-pack/ws2 if present and verified (using hardened O_NOFOLLOW
     checks + exact allowlist + prevalidated_manifest); otherwise runs full prep:
       - Reference deterministic record (2 passes) -> checks SHA-256 + witness bitwise repeatability.
       - Exports deterministic non-zero FP32 LoRA fixture checkpoint + records held-out fixture ref.
       - Measures 3 reference timing runs -> freezes task/timing_ref.json.
       - Freezes input digests into task/formulation.json.
       - Verifies unchanged reference skip-timing PASS and --final UNAVAILABLE/no_benefit.
       - Runs fast acceptance controls suite (unless RESEARCHBOOST_SKIP_CONTROLS=1).
  5. Cleans all temporary files under /tmp before handing off to unprivileged user `agent`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_pack  # noqa: E402

WS = Path("/opt/researchboost/ws")
BENCH_JSON = WS / "bench/bench.json"
BENCH_PY = WS / "bench/bench.py"
ORACLE_PY = WS / "bench/oracle_audit.py"
CONTROLS_PY = WS / "bench/controls.py"
REF_TREE = WS / "targets/reference"
PY = sys.executable
TASK_NAME = "lingbot_video_moe"
PREP_VERSION = 1
STARTED = time.time()

# Exact 26 pinned offline asset files (bytes, sha256) for
# Robbyant/lingbot-video-moe-30b-a3b @ f2e538f64afe00cc4ae674db2aeb52e2945edfd5 (Apache-2.0)
# plus the 4 deterministic disjoint frozen data splits (record, timing, smoke, fixture).
# Total: 60,502,013,784 bytes (56.347 GiB); manifest sha256 = 32bc5c60ac8538a74184d0e904e637c7e6d6698c26bf0b49bb29920fc40a3b39.
PINNED_ASSET_FILES: dict[str, tuple[int, str]] = {
    "data/fixture.safetensors": (25171360, "3875a702ae395802fa88140e7683dcf863737710746faad30e93b7293cc98f5d"),
    "data/fixture_meta.json": (2635, "f503ef9de051fc3c4cb7839e10c6e7f5ed14c7b7eb7a4bc222ebed2cdee53e10"),
    "data/record.safetensors": (75513944, "d1978dd73d61367d4b4776bab116f3d49b76b352f8b8d63724e9fb64b106accd"),
    "data/record_meta.json": (7845, "2d476ff750ac1ba4d2ac3a48ebf01a5a44fe8bc81b93d53cc0255e7254edf835"),
    "data/smoke.safetensors": (2458336, "cb41000e0874c06eb1ee7528313cd5160e5780f53d4635e996a5663d0f6e2f04"),
    "data/smoke_meta.json": (1293, "56571e67098ed97ca81c3efc3adad0b2eaac335996dd01ee2082743fd4cb8903"),
    "data/timing.safetensors": (125856592, "5d32933066c14d48b710bc8094309fe71b143083b68e41737acb238db3f8243f"),
    "data/timing_meta.json": (13123, "9456098a1492585c3cc6d09179c9488a6e4c813428b77a1ec232119e880c5661"),
    "lingbot/README.md": (11291, "81cc93227f9b25055b55338527454880d1a6785b76125459173a7c1a695cd98d"),
    "lingbot/model_index.json": (489, "92d1b6552667974106ef65d5595a673e66f85dcb68a9dac4f1406819c4c7d569"),
    "lingbot/scheduler/scheduler_config.json": (128, "74bdc2c22a985d24b6e053f17ab93139d048a8466b6fa77a98d52d518e8276ae"),
    "lingbot/transformer/config.json": (825, "4358bd2fc7ee39fe40b2a8ee02b5ccfd85d28b7294cdad50bc0a2f95881e110c"),
    "lingbot/transformer/diffusion_pytorch_model-00001-of-00013.safetensors": (4735021800, "c20447e646d912ec373901782b0f08891e91dcc0580f3c1fa0435f0db9e228f7"),
    "lingbot/transformer/diffusion_pytorch_model-00002-of-00013.safetensors": (4605704096, "b35d97c040e8892f4a2a05a0f4749104e2a1add9bfc0b778988aa0e758b58522"),
    "lingbot/transformer/diffusion_pytorch_model-00003-of-00013.safetensors": (4605704128, "3f251fd8253966ff108cc6f52cda8debafbc34b74e52b9e8cd2100955c15443b"),
    "lingbot/transformer/diffusion_pytorch_model-00004-of-00013.safetensors": (4998898704, "eb1bcacd77bbc678f85d05f6f807dc9e05edea2335e714865ad4ec8144a8c183"),
    "lingbot/transformer/diffusion_pytorch_model-00005-of-00013.safetensors": (4999967560, "d42da6fece19fd1f140ff9233d79445bef5c1fe5bd436bdf2615ad1285f18571"),
    "lingbot/transformer/diffusion_pytorch_model-00006-of-00013.safetensors": (4999968760, "fdcc880321705c16586ee6f4a82d18336c9ca8989a1a6626c90093dd0e57d719"),
    "lingbot/transformer/diffusion_pytorch_model-00007-of-00013.safetensors": (4999968760, "2160ee9b20678165f40e4797b4876ad7dc7912d483dd835894c0acc627cf0423"),
    "lingbot/transformer/diffusion_pytorch_model-00008-of-00013.safetensors": (4998854096, "8d3d555060bf4ab26a2e21fb980e408c42c4921732f2ad3e39877849ccbd12ea"),
    "lingbot/transformer/diffusion_pytorch_model-00009-of-00013.safetensors": (4605704160, "4038d735dd6a531c2781bd0496ebf3e4b980309a224ebc10c8f5aa0df5e07d7b"),
    "lingbot/transformer/diffusion_pytorch_model-00010-of-00013.safetensors": (4605704176, "e94095348f9bf7c21bec7cd21acb49077e4526ca2c574fbc18f31717448872a1"),
    "lingbot/transformer/diffusion_pytorch_model-00011-of-00013.safetensors": (4605704176, "9e4b95693f4fc0f38b1dd52fc42d77ad6043e62e3e70f47ea207d78625a637d3"),
    "lingbot/transformer/diffusion_pytorch_model-00012-of-00013.safetensors": (4998898704, "fbb274d2e725b80d98764cfa0912c3cb0bfe787603f5b8f21297c5e6f38150a2"),
    "lingbot/transformer/diffusion_pytorch_model-00013-of-00013.safetensors": (2512787328, "4368d70798627438e3408d218f25509af3ac3facac8b0d02095d832f4795e8c6"),
    "lingbot/transformer/diffusion_pytorch_model.safetensors.index.json": (89475, "5ed2c588f7e3e5c98bef4c7a55eed95e51fc65d70145b3ee3128180d0d825087"),
}

# (start_sample_idx, count, gbs, long_frames, short_frames, height, width)
EXPECTED_DATA_SPLITS: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "data/record_meta.json": (0, 24, 8, 49, 21, 480, 832),
    "data/timing_meta.json": (24, 40, 8, 49, 21, 480, 832),
    "data/smoke_meta.json": (64, 4, 4, 9, 5, 256, 384),
    "data/fixture_meta.json": (68, 8, 8, 49, 21, 480, 832),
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
        "task/fixture/init_lora.safetensors",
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
        for chunk in iter(lambda: f.read(16 << 20), b""):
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
    # Verify nvidia-smi reports container-local PIDs matching os.getpid() so GPU interference monitoring is valid.
    pid_probe = (
        "import os, subprocess, torch\n"
        "_t = torch.empty((1,), device='cuda:0')\n"
        "torch.cuda.synchronize()\n"
        "out = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)\n"
        "pids = {int(x.strip()) for x in out.splitlines() if x.strip().isdigit()}\n"
        "me = os.getpid()\n"
        "print(f'me={me} visible={sorted(pids)}')\n"
        "if me not in pids:\n"
        "    raise SystemExit(f'NVML PID namespace mismatch: worker pid {me} not in nvidia-smi compute apps {sorted(pids)}')\n"
    )
    probe_out = subprocess.check_output([PY, "-c", pid_probe], text=True).strip()
    log(f"nvml pid namespace ok: {probe_out}")
    return gpus


def check_assets(assets_root: Path) -> str:
    manifest_p = assets_root / "manifest.json"
    if not manifest_p.is_file() or manifest_p.is_symlink():
        raise RuntimeError(f"Missing {manifest_p}. Run prepare_lingbot_moe_assets.py before starting a trial.")
    unpinned = [k for k, (sz, sh) in PINNED_ASSET_FILES.items() if not isinstance(sz, int) or not isinstance(sh, str) or len(sh) != 64]
    if unpinned:
        raise RuntimeError(f"Refusing unpinned asset digests in bootstrap.py: {unpinned[:5]} (total {len(unpinned)})")
    manifest = prep_pack.read_json_nofollow(assets_root, Path("manifest.json"))
    if manifest.get("schema") != "researchboost-lingbot-video-moe-assets@1":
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
    expected_paths = set(PINNED_ASSET_FILES.keys())
    if set(by_path.keys()) != expected_paths:
        missing = sorted(expected_paths - set(by_path.keys()))
        extra = sorted(set(by_path.keys()) - expected_paths)
        raise RuntimeError(f"Assets manifest.json path mismatch: missing={missing}, extra={extra}")

    def _verify_one(rel: str) -> None:
        entry = by_path[rel]
        st = prep_pack.assert_no_symlink_under(assets_root, Path(rel), expect_file=True)
        want_sz = int(entry["bytes"])
        if st.st_size != want_sz:
            raise RuntimeError(f"Corrupt asset {rel}: bytes {st.st_size} != {want_sz}")
        pin_sz, pin_sha = PINNED_ASSET_FILES[rel]
        if pin_sz is not None and st.st_size != pin_sz:
            raise RuntimeError(f"Pinned size mismatch for {rel}: got {st.st_size} != {pin_sz}")
        want_sha = str(entry["sha256"])
        got_sha = prep_pack.sha256_file(assets_root / rel)
        if got_sha != want_sha:
            raise RuntimeError(f"Corrupt asset {rel}: sha256 {got_sha} != {want_sha}")
        if pin_sha is not None and got_sha != pin_sha:
            raise RuntimeError(f"Pinned SHA-256 mismatch for {rel}: got {got_sha} != {pin_sha}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_verify_one, sorted(by_path.keys())))

    from safetensors import safe_open
    t_idx = prep_pack.read_json_nofollow(assets_root, Path("lingbot/transformer/diffusion_pytorch_model.safetensors.index.json"))
    wmap = t_idx.get("weight_map")
    if not isinstance(wmap, dict) or len(wmap) != 977:
        raise RuntimeError(f"Unexpected transformer index weight_map length: {len(wmap) if isinstance(wmap, dict) else type(wmap).__name__}")
    for sh_name in set(wmap.values()):
        if not isinstance(sh_name, str) or Path(sh_name).name != sh_name or f"lingbot/transformer/{sh_name}" not in by_path:
            raise RuntimeError(f"Unexpected or unpinned transformer shard reference: {sh_name!r}")

    seen_ids: set[int] = set()
    for split_rel, (start_id, count, gbs, long_f, short_f, h, w) in EXPECTED_DATA_SPLITS.items():
        split_name = Path(split_rel).name.removesuffix("_meta.json")
        want_shard = f"{split_name}.safetensors"
        rows = prep_pack.read_json_nofollow(assets_root, Path(split_rel))
        if not isinstance(rows, list) or len(rows) != count:
            raise RuntimeError(f"{split_rel}: expected {count} samples, got {len(rows) if isinstance(rows, list) else type(rows).__name__}")
        shard_p = assets_root / "data" / want_shard
        prep_pack.assert_no_symlink_under(assets_root, Path("data") / want_shard, expect_file=True)
        with safe_open(str(shard_p), framework="pt", device="cpu") as fh:
            want_keys: set[str] = set()
            half = gbs // 2
            for pos, row in enumerate(rows):
                sid = int(row["sample_idx"])
                want_sid = start_id + pos
                if sid != want_sid or sid in seen_ids:
                    raise RuntimeError(f"{split_rel}[{pos}]: sample_idx={sid} != {want_sid}")
                seen_ids.add(sid)
                want_nf = long_f if (pos % gbs) < half else short_f
                if (int(row["num_frames"]), int(row["height"]), int(row["width"])) != (want_nf, h, w):
                    raise RuntimeError(f"{split_rel}[{pos}]: unexpected video shape {row}")
                if row.get("shard") != want_shard:
                    raise RuntimeError(f"{split_rel}[{pos}]: shard={row.get('shard')!r} != {want_shard!r}")
                lk, ck = f"s{sid}_latent", f"s{sid}_context"
                if row.get("latent_key") != lk or row.get("context_key") != ck:
                    raise RuntimeError(f"{split_rel}[{pos}]: non-canonical tensor keys {row.get('latent_key')!r}, {row.get('context_key')!r}")
                l_sl, c_sl = fh.get_slice(lk), fh.get_slice(ck)
                want_lshape = [16, (want_nf - 1) // 4 + 1, h // 8, w // 8]
                want_tlen = int(row["text_len"])
                if str(l_sl.get_dtype()) != "BF16" or list(l_sl.get_shape()) != want_lshape:
                    raise RuntimeError(f"{want_shard}/{lk}: header mismatch {l_sl.get_dtype()} {l_sl.get_shape()} != BF16 {want_lshape}")
                if str(c_sl.get_dtype()) != "BF16" or list(c_sl.get_shape()) != [want_tlen, 2560]:
                    raise RuntimeError(f"{want_shard}/{ck}: header mismatch {c_sl.get_dtype()} {c_sl.get_shape()} != BF16 [{want_tlen}, 2560]")
                want_keys.update((lk, ck))
            if set(fh.keys()) != want_keys:
                raise RuntimeError(f"{want_shard}: unexpected extra/missing tensor keys")

    m_sha = prep_pack.sha256_file(manifest_p)
    log(f"assets verified ({len(by_path)} files, {len(seen_ids)} disjoint samples, manifest sha256={m_sha[:12]}...)")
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
        smoke_json = str(assets_root / "data/smoke_meta.json")
        run_py(
            str(BENCH_PY), "make-record",
            "--tree", str(REF_TREE),
            "--out", str(WS / "bench/records/ref"),
            "--steps", str(cfg["record"]["smoke_num_steps"]),
            "--global-batch-size", str(cfg["record"].get("smoke_global_batch_size", 4)),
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
        proc = run_py(str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(q_out), "--quick", check=False)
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

    try:
        cur_driver_ver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0].strip()
    except Exception:
        cur_driver_ver = ""
    try:
        cur_topo_summary = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True).strip().splitlines()[:4]
    except Exception:
        cur_topo_summary = []

    used_pack = False
    bitwise_repeat = None
    pack_meta: dict | str = "no pack found"
    for candidate_packs in (assets_root / "pack", Path("/opt/researchboost/prep-pack")):
        pr, pm = prep_pack.find(TASK_NAME, world_size, ws_hash, PREP_VERSION, packs=candidate_packs)
        if pr is None or not isinstance(pm, dict):
            pack_meta = f"{pm}"
            continue
        pack_root, pack_meta = pr, pm
        gpu_names = [g["name"] for g in gpus]
        driver_ok = (not trust_pack) or (bool(cur_driver_ver) and pm.get("driver_version") == cur_driver_ver)
        topo_ok = (not trust_pack) or (bool(cur_topo_summary) and pm.get("gpu_topology_summary") == cur_topo_summary)
        if not (
            pack_meta.get("packages_sha256") == pkg_hash
            and pack_meta.get("gpu_names") == gpu_names
            and pack_meta.get("assets_manifest_sha256") == manifest_sha
            and pack_meta.get("reference_commit") == cfg["reference_commit"]
            and driver_ok
            and topo_ok
        ):
            log(f"prep-pack at {pack_root} skipped due to hardware/driver/package/asset mismatch")
            continue
        try:
            log(f"matching prep-pack found at {pack_root}; verifying & restoring...")
            raw_pman = prep_pack.read_json_nofollow(pack_root, Path(prep_pack.MANIFEST))
            if not isinstance(raw_pman, dict) or set(raw_pman.keys()) != ALLOWED_PACK_FILES:
                raise RuntimeError(
                    f"Prep-pack manifest file set mismatch: got {sorted(raw_pman.keys()) if isinstance(raw_pman, dict) else type(raw_pman).__name__}"
                )
            for rel, want in raw_pman.items():
                rp = Path(rel)
                if rp.is_absolute() or ".." in rp.parts or not isinstance(want, dict):
                    raise RuntimeError(f"Disallowed entry in prep-pack manifest: {rel!r}")
                lst = prep_pack.assert_no_symlink_under(pack_root, Path("files") / rp, expect_file=True)
                mode = int(want.get("mode", 0o644))
                if (mode & 0o7111) != 0 or (lst.st_mode & 0o7111) != 0:
                    raise RuntimeError(f"Refusing executable/special mode in prep-pack for {rel!r}")
            pack_files = prep_pack.verify(pack_root, prevalidated_manifest=raw_pman)
            _clear_restored_artifacts()
            for rel in sorted(pack_files.keys()):
                prep_pack.assert_no_symlink_under(pack_root, Path("files") / Path(rel), expect_file=True)
                src = pack_root / "files" / rel
                dst = WS / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                fd = prep_pack.open_regular_nofollow(src)
                try:
                    with os.fdopen(fd, "rb") as fin:
                        fd = -1
                        with open(dst, "wb") as fout:
                            shutil.copyfileobj(fin, fout)
                finally:
                    if fd >= 0:
                        os.close(fd)
                os.chown(dst, 0, 0)
                os.chmod(dst, 0o644)
            tref_chk = json.loads((WS / "task/timing_ref.json").read_text(encoding="utf-8"))
            mw = tref_chk.get("mean_windows_sec")
            sp = tref_chk.get("spread")
            sf = tref_chk.get("spread_flag")
            import math as _math
            if (
                not isinstance(mw, list)
                or len(mw) != len(cfg["timing"]["windows"])
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and _math.isfinite(x) and x > 0.0 for x in mw)
                or not isinstance(sp, (int, float))
                or isinstance(sp, bool)
                or not _math.isfinite(sp)
                or sp < 0.0
                or not isinstance(sf, bool)
            ):
                raise RuntimeError("Restored task/timing_ref.json failed window/spread schema validation")
            if trust_pack:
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
                break
            log(f"pack verification failed at {pack_root} (status={chk.get('status')}, tier={got_tier}, claims_bw={pack_claims_bw}); cleaning up")
            _clear_restored_artifacts()
        except Exception as exc:  # noqa: BLE001
            log(f"prep-pack at {pack_root} rejected ({exc}); cleaning up and trying fallback")
            _clear_restored_artifacts()
    if not used_pack:
        log(f"no prep-pack used ({pack_meta}); running full bootstrap preparation")

    controls_info = None
    if not used_pack:
        rec_steps = int(cfg["record"]["num_steps"])
        _clear_restored_artifacts()
        ref1 = WS / "bench/records/ref"
        ref2 = Path("/tmp/prep_ref_record_2")
        shutil.rmtree(ref1, ignore_errors=True)
        shutil.rmtree(ref2, ignore_errors=True)

        log("1/6 recording deterministic reference (pass 1) + exporting non-zero LoRA fixture checkpoint")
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
            "--expected-mode", "record",
            "--expected-steps", str(rec_steps),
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

        log("3/6 recording reference training digests on held-out fixture split")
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
        fix_q_bw = bool(((chk_q.get("correctness") or {}).get("fixture_audit") or {}).get("bitwise"))
        bitwise_repeat = bool(bitwise_repeat and fix_q_bw)

        f_out = Path("/tmp/rb_bootstrap/ref_final")
        for attempt in range(1, 4):
            shutil.rmtree(f_out, ignore_errors=True)
            run_py(str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(f_out), "--final", "--force-timed-audit", check=False)
            chk_f = json.loads((f_out / "check.json").read_text(encoding="utf-8"))
            (WS / "runs/bootstrap/ref_final").mkdir(parents=True, exist_ok=True)
            shutil.copy2(f_out / "check.json", WS / "runs/bootstrap/ref_final/check.json")
            shutil.rmtree(f_out, ignore_errors=True)
            if chk_f.get("status") == "INVALID" and attempt < 3:
                log(f"reference --final returned INVALID (attempt {attempt}); retrying")
                time.sleep(5)
                continue
            corr_f = chk_f.get("correctness") or {}
            ta_ok = isinstance(corr_f.get("timed_audit"), dict) and corr_f["timed_audit"].get("passed") is True
            ra_ok = isinstance(corr_f.get("record_audit"), dict) and corr_f["record_audit"].get("passed") is True
            fa_ok = isinstance(corr_f.get("fixture_audit"), dict) and corr_f["fixture_audit"].get("passed") is True
            if chk_f.get("status") != "UNAVAILABLE" or corr_f.get("verdict") != "no_benefit" or not (ta_ok and ra_ok and fa_ok):
                raise RuntimeError(
                    f"Expected unchanged reference --final --force-timed-audit UNAVAILABLE/no_benefit with all audits passing "
                    f"(timed={ta_ok}, record={ra_ok}, fixture={fa_ok}), got: {chk_f}"
                )
            log(f"reference --final confirmed UNAVAILABLE/no_benefit + 5-step timed/record/fixture PASS (speedup={chk_f['performance'].get('speedup'):.5f})")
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
