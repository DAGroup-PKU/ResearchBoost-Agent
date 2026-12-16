"""Startup preparation for researchboost/anyflow2_h3_t2va (runs as root before agent starts).

Verifies:
  1. Hardware: 2 x Hopper (cc 9.x) GPUs with >= 75 GiB each, NVML PID namespace visibility,
     and AF_UNIX socket support under /tmp.
  2. All 30 pinned offline asset files (22 MiniMaxAI/MiniMax-H3 runtime files + 8 disjoint
     precomputed Qwen3-VL layer-50 prompt embedding split files) against
     /opt/researchboost/assets/manifest.json (exact bytes + SHA-256).
  3. Stamps reference_commit into bench/bench.json.
  4. Restores matching hardware preparation pack from $ASSETS/pack/ws2 or
     /opt/researchboost/prep-pack/ws2 if present and verified (O_NOFOLLOW + allowlist +
     prevalidated_manifest); otherwise runs full prep (2x reference deterministic record
     repeatability, fixture_manifest + held-out fixture ref, 3x timing ref, freeze-inputs,
     unchanged ref --skip-timing PASS & --final --force-timed-audit UNAVAILABLE/no_benefit,
     and fast controls unless RESEARCHBOOST_SKIP_CONTROLS=1).
  5. Cleans /tmp before handing off to unprivileged user `agent`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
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
TASK_NAME = "anyflow2_h3_t2va"
PREP_VERSION = 1
STARTED = time.time()

# Exact 30 pinned offline asset files (bytes, sha256):
# 22 MiniMaxAI/MiniMax-H3 @ 12253298adb81e36757eabebb81d2ba1c0cc70cc files (61.729 GiB)
# + 8 disjoint precomputed Qwen3-VL layer-50 prompt embedding files.
PINNED_ASSET_FILES: dict[str, tuple[int | None, str | None]] = {
    "data/fixture.safetensors": (3065680, "0dfe89cc399ebbc40815f2fe346db72d2892993bd000623c4e3bbcef872917b5"),
    "data/fixture_meta.json": (3791, "0339f9e930c28447737d6d1520007f96260d0d11a9d7d5473cd6692bbd5d1a52"),
    "data/record.safetensors": (6448848, "340644cd0109564c34365ccd569314bde89d108bc81e5c79a41788a8d62070de"),
    "data/record_meta.json": (7349, "b1e8557c94576c08d8b2e218941c4a938ed9deb65239e5d4fa34127208078654"),
    "data/smoke.safetensors": (1640544, "3ce16fb9dfd1c54568494ef28dacfc6f8c64b1a46c9ee4ee17f2d83a6892812a"),
    "data/smoke_meta.json": (2017, "63f1ccd61d91699ddfc4ae5b92701a37f4f2249a4441e1c042c5d6c4ec6075b3"),
    "data/timing.safetensors": (9534824, "da51564bf720e7cedea8085325811d32029ff47c78a247ccee9368de17757071"),
    "data/timing_meta.json": (10912, "5c2f2a8b0542a0f5d38adaaa19d9c5567522f19e7fe44aed42e24fb8d0a10746"),
    "h3/LICENSE": (17604, "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"),
    "h3/README.md": (38489, "059f4722e2e9331c8c128fd9b11e53e5afab8c002076329cfff1a12c6b3b8f2e"),
    "h3/audio_scheduler/scheduler_config.json": (96, "804780f7133477067bd6bbfbc02dc8b3cf9feeb400f97c08f5b1d5f6cbab3840"),
    "h3/model_index.json": (2936, "5a587fe13b2371427415ac892463142683aefcd8d322e274a3a095eac37ac7d2"),
    "h3/scheduler/scheduler_config.json": (97, "8fa6c3aa70dc9e691e1a6df899fd1b6f75f70481a27cee6e18a303817075c304"),
    "h3/transformer/config.json": (546, "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae"),
    "h3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors": (4825958704, "2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028"),
    "h3/transformer/diffusion_pytorch_model-00002-of-00014.safetensors": (4702158032, "2c4d362eddd2802180ac9c744849eb9ba8d9c8b984bdf9822cb02ed004b29184"),
    "h3/transformer/diffusion_pytorch_model-00003-of-00014.safetensors": (4933368192, "949c5aafbbfa5654da730a6a7fafd75adb164d0857b095a30e8bb6d390887d69"),
    "h3/transformer/diffusion_pytorch_model-00004-of-00014.safetensors": (4567069608, "eef7616790105ee839766bb2027203bf2c0d87c6aa038dca84145a8675f5ce28"),
    "h3/transformer/diffusion_pytorch_model-00005-of-00014.safetensors": (4702158080, "43fdf42d638e8bc6745f713fae80c93bb301807a1a5ae7249344ce28e202a494"),
    "h3/transformer/diffusion_pytorch_model-00006-of-00014.safetensors": (4933368232, "6442510b34d173653f0cce5c964b935395a8f7accf0b9cc0aa31aec59805239d"),
    "h3/transformer/diffusion_pytorch_model-00007-of-00014.safetensors": (4567069608, "29f48f535c91dac76496ca821eeb16ca24bc4caf3f0cae8b920a89b1f966da6d"),
    "h3/transformer/diffusion_pytorch_model-00008-of-00014.safetensors": (4702158080, "c711b096c764bd60f0b8b6ad49518bfab6d614fb788c725add8741c0674a4cd8"),
    "h3/transformer/diffusion_pytorch_model-00009-of-00014.safetensors": (4933368232, "44428defe3976cbb87635ad200b958199e739986697cd29fdf27aeb7294b5944"),
    "h3/transformer/diffusion_pytorch_model-00010-of-00014.safetensors": (4567069608, "3d44939c374c9da382e9c6877e1946adf7b84e08c7a881c068f228d6849411c9"),
    "h3/transformer/diffusion_pytorch_model-00011-of-00014.safetensors": (4702158080, "224d24430b58127a5577721084e0e704a0e74ec96dd7c35bc6fc0994ebd87c33"),
    "h3/transformer/diffusion_pytorch_model-00012-of-00014.safetensors": (4933368232, "48fa2bd8fe134eef565ab2464f1c2589a6657cba0d14283dfc06b532f8961f3c"),
    "h3/transformer/diffusion_pytorch_model-00013-of-00014.safetensors": (4567069608, "be5b4b1809f9d546ffd4b3fcf41e5c1e02b819125caa6bc105c109b04c051bd3"),
    "h3/transformer/diffusion_pytorch_model-00014-of-00014.safetensors": (4644161920, "8fbd5e6c1fb1df7ce988ca90f3d59e7610e465c7517e4b344eda4a214ba4b97d"),
    "h3/transformer/diffusion_pytorch_model.safetensors.index.json": (64488, "ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e"),
    "h3/vae/config.json": (2011, "78f67deec3d63aae807f2bfe7154bc1e26f6372cb20b63265fcbae1b62bb5745"),
}

# (split_rel, start_global_index, num_samples)
EXPECTED_DATA_SPLITS: list[tuple[str, int, int]] = [
    ("data/record_meta.json", 0, 16),
    ("data/timing_meta.json", 16, 24),
    ("data/fixture_meta.json", 40, 8),
    ("data/smoke_meta.json", 48, 4),
]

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
        "task/formulation.json",
        "task/timing_ref.json",
    }
)


def log(msg: str) -> None:
    print(f"[bootstrap {time.strftime('%H:%M:%S')} +{time.time() - STARTED:.0f}s] {msg}", flush=True)


def run_py(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [PY, "-I", *args]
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
    gpus = json.loads(subprocess.check_output([PY, "-I", "-c", code], text=True))
    want_n = int(cfg["world_size"])
    want_cc = int(cfg.get("required_gpu_cc_major", 9))
    min_mem = float(cfg.get("min_gpu_mem_gib", 75.0))
    if len(gpus) != want_n:
        raise RuntimeError(f"Expected {want_n} GPUs, found {len(gpus)}: {gpus}")
    for g in gpus:
        if g["cc"][0] != want_cc:
            raise RuntimeError(f"GPU {g['index']} ({g['name']}) has cc {g['cc']}, expected major {want_cc}")
        if g["mem_gib"] < min_mem:
            raise RuntimeError(f"GPU {g['index']} ({g['name']}) has {g['mem_gib']} GiB < {min_mem} GiB")
    log(f"hardware ok: {gpus}")
    pid_probe = (
        "import os, subprocess, torch\n"
        "_t = torch.empty((1,), device='cuda:0')\n"
        "torch.cuda.synchronize()\n"
        "out = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)\n"
        "pids = {int(x.strip()) for x in out.splitlines() if x.strip().isdigit()}\n"
        "me = os.getpid()\n"
        "print(f'me={me} visible={sorted(pids)}')\n"
        "if me not in pids:\n"
        "    raise SystemExit(f'NVML PID namespace mismatch: worker pid {me} not in {sorted(pids)}')\n"
    )
    log("nvml pid namespace ok: " + subprocess.check_output([PY, "-I", "-c", pid_probe], text=True).strip())
    return gpus


def check_assets(assets_root: Path) -> str:
    manifest_p = assets_root / "manifest.json"
    if not manifest_p.is_file() or manifest_p.is_symlink():
        raise RuntimeError(f"Missing {manifest_p}. Run prepare_h3_t2va_assets.py before starting a trial.")
    unpinned = [k for k, (sz, sh) in PINNED_ASSET_FILES.items() if not isinstance(sz, int) or not isinstance(sh, str) or len(sh) != 64]
    if unpinned:
        raise RuntimeError(f"Refusing unpinned asset digests in bootstrap.py: {unpinned[:5]} (total {len(unpinned)})")
    manifest = prep_pack.read_json_nofollow(assets_root, Path("manifest.json"))
    if manifest.get("schema") != "researchboost.assets.manifest/v1" or manifest.get("task") != "researchboost/anyflow2_h3_t2va":
        raise RuntimeError(f"Unexpected asset manifest header: schema={manifest.get('schema')!r} task={manifest.get('task')!r}")
    files_map = manifest.get("files")
    if not isinstance(files_map, dict) or set(files_map.keys()) != set(PINNED_ASSET_FILES.keys()):
        got = set(files_map.keys()) if isinstance(files_map, dict) else set()
        want = set(PINNED_ASSET_FILES.keys())
        raise RuntimeError(f"Assets manifest.json path mismatch: missing={sorted(want - got)}, extra={sorted(got - want)}")

    def _verify_one(rel: str) -> None:
        entry = files_map[rel]
        st = prep_pack.assert_no_symlink_under(assets_root, Path(rel), expect_file=True)
        pin_sz, pin_sha = PINNED_ASSET_FILES[rel]
        assert pin_sz is not None and pin_sha is not None
        if st.st_size != int(entry["bytes"]) or st.st_size != pin_sz:
            raise RuntimeError(f"Size mismatch for {rel}: disk={st.st_size} manifest={entry['bytes']} pin={pin_sz}")
        got_sha = prep_pack.sha256_file(assets_root / rel)
        if got_sha != str(entry["sha256"]) or got_sha != pin_sha:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: disk={got_sha} pin={pin_sha}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_verify_one, sorted(files_map.keys())))

    from safetensors import safe_open
    t_idx = prep_pack.read_json_nofollow(assets_root, Path("h3/transformer/diffusion_pytorch_model.safetensors.index.json"))
    wmap = t_idx.get("weight_map")
    if not isinstance(wmap, dict) or not wmap:
        raise RuntimeError("Invalid h3 transformer index weight_map")
    for sh_name in set(wmap.values()):
        if not isinstance(sh_name, str) or Path(sh_name).name != sh_name or f"h3/transformer/{sh_name}" not in files_map:
            raise RuntimeError(f"Unpinned transformer shard reference: {sh_name!r}")

    seen_ids: set[int] = set()
    for split_rel, start_id, count in EXPECTED_DATA_SPLITS:
        split_name = Path(split_rel).name.removesuffix("_meta.json")
        meta = prep_pack.read_json_nofollow(assets_root, Path(split_rel))
        rows = meta.get("samples") if isinstance(meta, dict) else None
        if not isinstance(rows, list) or len(rows) != count:
            raise RuntimeError(f"{split_rel}: expected {count} samples")
        shard_rel = Path(f"data/{split_name}.safetensors")
        prep_pack.assert_no_symlink_under(assets_root, shard_rel, expect_file=True)
        with safe_open(str(assets_root / shard_rel), framework="pt", device="cpu") as fh:
            want_keys: set[str] = set()
            for pos, row in enumerate(rows):
                gid = int(row["global_index"])
                if int(row["split_index"]) != pos or gid != start_id + pos or gid in seen_ids:
                    raise RuntimeError(f"{split_rel}[{pos}]: invalid global/split index {row}")
                seen_ids.add(gid)
                ntok = int(row["num_tokens"])
                ek, tk = f"s{pos:02d}_prompt_embeds", f"s{pos:02d}_text_token_tags"
                e_sl, t_sl = fh.get_slice(ek), fh.get_slice(tk)
                if str(e_sl.get_dtype()) != "BF16" or list(e_sl.get_shape()) != [ntok, 5120]:
                    raise RuntimeError(f"{shard_rel}/{ek}: unexpected {e_sl.get_dtype()} {e_sl.get_shape()}")
                if str(t_sl.get_dtype()) != "I64" or list(t_sl.get_shape()) != [ntok]:
                    raise RuntimeError(f"{shard_rel}/{tk}: unexpected {t_sl.get_dtype()} {t_sl.get_shape()}")
                want_keys.update((ek, tk))
            if set(fh.keys()) != want_keys:
                raise RuntimeError(f"{shard_rel}: unexpected extra/missing tensor keys")

    m_sha = prep_pack.sha256_file(manifest_p)
    log(f"assets verified ({len(files_map)} files, {len(seen_ids)} disjoint prompts, manifest sha256={m_sha[:12]}...)")
    return m_sha


def _clear_restored_artifacts() -> None:
    for rel_dir in ("bench/records/ref", "bench/records/fixture_ref", "task/fixture"):
        p = WS / rel_dir
        if p.is_symlink():
            p.unlink(missing_ok=True)
        elif p.exists():
            shutil.rmtree(p, ignore_errors=True)
    for rel_file in ("task/formulation.json", "task/timing_ref.json", "task/ready.json"):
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
        rcfg = cfg["record"]
        run_py(
            str(BENCH_PY), "make-record",
            "--tree", str(REF_TREE),
            "--out", str(WS / "bench/records/ref"),
            "--steps", str(rcfg["smoke_num_steps"]),
            "--global-batch-size", str(rcfg["smoke_global_batch_size"]),
            "--latent-frames", str(rcfg["smoke_latent_frames"]),
            "--latent-height", str(rcfg["smoke_latent_height"]),
            "--latent-width", str(rcfg["smoke_latent_width"]),
            "--data-json", str(assets_root / "data/smoke_meta.json"),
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
        log(f"smoke preparation finished in {time.time() - STARTED:.1f}s")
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
    bitwise_repeat = False
    pack_meta: dict | str = "no pack found"
    for candidate_packs in (assets_root / "pack", Path("/opt/researchboost/prep-pack")):
        pr, pm = prep_pack.find(TASK_NAME, world_size, ws_hash, PREP_VERSION, packs=candidate_packs)
        if pr is None or not isinstance(pm, dict):
            pack_meta = str(pm)
            continue
        pack_root, pack_meta = pr, pm
        driver_ok = (not trust_pack) or (bool(cur_driver_ver) and pm.get("driver_version") == cur_driver_ver)
        topo_ok = (not trust_pack) or (bool(cur_topo_summary) and pm.get("gpu_topology_summary") == cur_topo_summary)
        if not (
            pack_meta.get("packages_sha256") == pkg_hash
            and pack_meta.get("gpu_names") == [g["name"] for g in gpus]
            and pack_meta.get("assets_manifest_sha256") == manifest_sha
            and pack_meta.get("reference_commit") == cfg["reference_commit"]
            and driver_ok
            and topo_ok
        ):
            log(f"prep-pack at {pack_root} skipped due to metadata mismatch")
            continue
        try:
            log(f"matching prep-pack found at {pack_root}; verifying & restoring...")
            raw_pman = prep_pack.read_json_nofollow(pack_root, Path(prep_pack.MANIFEST))
            if not isinstance(raw_pman, dict) or set(raw_pman.keys()) != ALLOWED_PACK_FILES:
                raise RuntimeError("Prep-pack manifest file set mismatch")
            for rel, want in raw_pman.items():
                lst = prep_pack.assert_no_symlink_under(pack_root, Path("files") / Path(rel), expect_file=True)
                mode = int(want.get("mode", 0o644))
                if (mode & 0o7111) != 0 or (lst.st_mode & 0o7111) != 0:
                    raise RuntimeError(f"Refusing executable/special mode in prep-pack for {rel!r}")
            pack_files = prep_pack.verify(pack_root, prevalidated_manifest=raw_pman)
            _clear_restored_artifacts()
            for rel in sorted(pack_files.keys()):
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
            if (
                not isinstance(mw, list)
                or len(mw) != len(cfg["timing"]["windows"])
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0.0 for x in mw)
                or not isinstance(sp, (int, float))
                or isinstance(sp, bool)
                or not math.isfinite(sp)
                or sp < 0.0
                or not isinstance(sf, bool)
            ):
                raise RuntimeError("Restored task/timing_ref.json failed validation")
            run_py(str(BENCH_PY), "verify-inputs" if trust_pack else "freeze-inputs")
            q_out = Path("/tmp/rb_bootstrap/pack_verify")
            shutil.rmtree(q_out, ignore_errors=True)
            pack_claims_bw = bool(pack_meta.get("reference_bitwise_repeatable"))
            # Write interim ready.json so bench.py honors the pack's validated N0 repeatability mode during verification.
            (WS / "task/ready.json").write_text(
                json.dumps({"mode": "pack-verify", "allow_n0_fast_path": pack_claims_bw}) + "\n",
                encoding="utf-8",
            )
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
            if proc.returncode == 0 and chk.get("status") == "PASS" and ((chk.get("correctness") or {}).get("fixture_audit") or {}).get("passed") is True and bw_ok:
                if not trust_pack:
                    run_py(str(BENCH_PY), "freeze-timing", "--out", str(WS / "task/timing"))
                used_pack = True
                bitwise_repeat = bool(pack_claims_bw and got_tier == "N0" and fix_bw)
                break
            log(f"pack verification failed at {pack_root} (status={chk.get('status')}, tier={got_tier}); cleaning up")
            _clear_restored_artifacts()
        except Exception as exc:  # noqa: BLE001
            log(f"prep-pack at {pack_root} rejected ({exc}); cleaning up")
            _clear_restored_artifacts()

    controls_info = None
    if not used_pack:
        log(f"no prep-pack used ({pack_meta}); running full bootstrap preparation")
        rec_steps = int(cfg["record"]["num_steps"])
        _clear_restored_artifacts()
        ref1 = WS / "bench/records/ref"
        ref2 = Path("/tmp/prep_ref_record_2")
        shutil.rmtree(ref1, ignore_errors=True)
        shutil.rmtree(ref2, ignore_errors=True)

        log("1/6 recording deterministic reference (pass 1) + fixture manifest")
        run_py(str(BENCH_PY), "make-record", "--tree", str(REF_TREE), "--out", str(ref1), "--steps", str(rec_steps), "--fixture-out", str(WS / "task/fixture"))
        log("2/6 recording deterministic reference (pass 2) to check bitwise repeatability")
        run_py(str(BENCH_PY), "make-record", "--tree", str(REF_TREE), "--out", str(ref2), "--steps", str(rec_steps))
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
            check=False,
        )
        bw_res = json.loads(bw_json.read_text(encoding="utf-8"))
        bitwise_repeat = bool(bw_res.get("bitwise"))
        log(f"reference bitwise repeatability: {bw_res}")
        shutil.rmtree(ref2, ignore_errors=True)

        log("3/6 recording reference digests on held-out non-zero lora_B fixture split")
        fix_ref = WS / "bench/records/fixture_ref"
        shutil.rmtree(fix_ref, ignore_errors=True)
        run_py(str(BENCH_PY), "make-fixture-ref", "--fixture-dir", str(WS / "task/fixture"), "--out", str(fix_ref))

        log("4/6 freezing reference timing baseline")
        run_py(str(BENCH_PY), "freeze-timing", "--out", str(WS / "task/timing"))

        log("5/6 freezing formulation inputs & verifying unchanged reference")
        run_py(str(BENCH_PY), "freeze-inputs")
        # Write interim ready.json so allow_n0_fast_path reflects measured bitwise repeatability during self-check.
        (WS / "task/ready.json").write_text(json.dumps({"mode": "full", "allow_n0_fast_path": bitwise_repeat}) + "\n", encoding="utf-8")

        q_out = Path("/tmp/rb_bootstrap/ref_quick")
        shutil.rmtree(q_out, ignore_errors=True)
        proc_q = run_py(str(BENCH_PY), "check", "--tree", str(REF_TREE), "--out", str(q_out), "--skip-timing", check=False)
        chk_q = json.loads((q_out / "check.json").read_text(encoding="utf-8"))
        (WS / "runs/bootstrap/ref_quick").mkdir(parents=True, exist_ok=True)
        shutil.copy2(q_out / "check.json", WS / "runs/bootstrap/ref_quick/check.json")
        shutil.rmtree(q_out, ignore_errors=True)
        if proc_q.returncode != 0 or chk_q.get("status") != "PASS":
            raise RuntimeError(f"Unchanged reference correctness check failed: {chk_q}")
        fix_q_bw = bool(((chk_q.get("correctness") or {}).get("fixture_audit") or {}).get("bitwise"))
        bitwise_repeat = bool(bitwise_repeat and fix_q_bw)
        log(f"reference correctness check PASSED (tier={chk_q['correctness'].get('measured_tier')}, bw={bitwise_repeat})")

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
                raise RuntimeError(f"Unexpected ref --final result: {chk_f}")
            log(f"reference --final confirmed UNAVAILABLE/no_benefit + 5-step inductive audit PASS (speedup={chk_f['performance'].get('speedup'):.5f})")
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
        "driver_version": cur_driver_ver,
        "gpu_topology_summary": cur_topo_summary,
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
