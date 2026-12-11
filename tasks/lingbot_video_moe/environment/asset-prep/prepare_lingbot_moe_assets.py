#!/usr/bin/env python3
"""Download, generate, and SHA-256 verify offline assets for researchboost/lingbot_video_moe.

Fetches the 18 required Apache-2.0 files (~56.134 GiB) from
`Robbyant/lingbot-video-moe-30b-a3b` pinned at revision
`f2e538f64afe00cc4ae674db2aeb52e2945edfd5` (skipping the unused `refiner/`,
`text_encoder/`, and `vae/` directories to match DiffSynth-Studio's official
`sft:train` stage).

Mirrors are tried in order (`modelscope -> hf-mirror -> hf`) with parallel
resumable downloads (`curl -C -`), exact byte checks, and full SHA-256
verification against HuggingFace LFS digests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

MODEL_REPO = 'Robbyant/lingbot-video-moe-30b-a3b'
MODEL_REV = 'f2e538f64afe00cc4ae674db2aeb52e2945edfd5'
MODEL_LICENSE = "apache-2.0"

# (relative_path, exact_bytes, lfs_sha256_or_none)
REQUIRED_FILES: list[tuple[str, int, str | None]] = [
    [
        "README.md",
        11291,
        "81cc93227f9b25055b55338527454880d1a6785b76125459173a7c1a695cd98d"
    ],
    [
        "model_index.json",
        489,
        "92d1b6552667974106ef65d5595a673e66f85dcb68a9dac4f1406819c4c7d569"
    ],
    [
        "scheduler/scheduler_config.json",
        128,
        "74bdc2c22a985d24b6e053f17ab93139d048a8466b6fa77a98d52d518e8276ae"
    ],
    [
        "transformer/config.json",
        825,
        "4358bd2fc7ee39fe40b2a8ee02b5ccfd85d28b7294cdad50bc0a2f95881e110c"
    ],
    [
        "transformer/diffusion_pytorch_model-00001-of-00013.safetensors",
        4735021800,
        "c20447e646d912ec373901782b0f08891e91dcc0580f3c1fa0435f0db9e228f7"
    ],
    [
        "transformer/diffusion_pytorch_model-00002-of-00013.safetensors",
        4605704096,
        "b35d97c040e8892f4a2a05a0f4749104e2a1add9bfc0b778988aa0e758b58522"
    ],
    [
        "transformer/diffusion_pytorch_model-00003-of-00013.safetensors",
        4605704128,
        "3f251fd8253966ff108cc6f52cda8debafbc34b74e52b9e8cd2100955c15443b"
    ],
    [
        "transformer/diffusion_pytorch_model-00004-of-00013.safetensors",
        4998898704,
        "eb1bcacd77bbc678f85d05f6f807dc9e05edea2335e714865ad4ec8144a8c183"
    ],
    [
        "transformer/diffusion_pytorch_model-00005-of-00013.safetensors",
        4999967560,
        "d42da6fece19fd1f140ff9233d79445bef5c1fe5bd436bdf2615ad1285f18571"
    ],
    [
        "transformer/diffusion_pytorch_model-00006-of-00013.safetensors",
        4999968760,
        "fdcc880321705c16586ee6f4a82d18336c9ca8989a1a6626c90093dd0e57d719"
    ],
    [
        "transformer/diffusion_pytorch_model-00007-of-00013.safetensors",
        4999968760,
        "2160ee9b20678165f40e4797b4876ad7dc7912d483dd835894c0acc627cf0423"
    ],
    [
        "transformer/diffusion_pytorch_model-00008-of-00013.safetensors",
        4998854096,
        "8d3d555060bf4ab26a2e21fb980e408c42c4921732f2ad3e39877849ccbd12ea"
    ],
    [
        "transformer/diffusion_pytorch_model-00009-of-00013.safetensors",
        4605704160,
        "4038d735dd6a531c2781bd0496ebf3e4b980309a224ebc10c8f5aa0df5e07d7b"
    ],
    [
        "transformer/diffusion_pytorch_model-00010-of-00013.safetensors",
        4605704176,
        "e94095348f9bf7c21bec7cd21acb49077e4526ca2c574fbc18f31717448872a1"
    ],
    [
        "transformer/diffusion_pytorch_model-00011-of-00013.safetensors",
        4605704176,
        "9e4b95693f4fc0f38b1dd52fc42d77ad6043e62e3e70f47ea207d78625a637d3"
    ],
    [
        "transformer/diffusion_pytorch_model-00012-of-00013.safetensors",
        4998898704,
        "fbb274d2e725b80d98764cfa0912c3cb0bfe787603f5b8f21297c5e6f38150a2"
    ],
    [
        "transformer/diffusion_pytorch_model-00013-of-00013.safetensors",
        2512787328,
        "4368d70798627438e3408d218f25509af3ac3facac8b0d02095d832f4795e8c6"
    ],
    [
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        89475,
        "5ed2c588f7e3e5c98bef4c7a55eed95e51fc65d70145b3ee3128180d0d825087"
    ]
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def candidate_urls(rel: str, source: str) -> list[str]:
    ms = f"https://modelscope.cn/models/{MODEL_REPO}/resolve/master/{rel}"
    hfm = f"https://hf-mirror.com/{MODEL_REPO}/resolve/{MODEL_REV}/{rel}"
    hf = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{rel}"
    if source == "modelscope":
        return [ms, hfm, hf]
    if source == "hf-mirror":
        return [hfm, hf, ms]
    if source == "hf":
        return [hf, hfm, ms]
    return [ms, hfm, hf]


def download_one(dst: Path, rel: str, expected_size: int, expected_sha: str | None, source: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == expected_size:
        got = sha256_file(dst)
        if expected_sha is None or got == expected_sha:
            print(f"[ok]   {rel} ({expected_size} bytes, sha256={got[:12]}...)", flush=True)
            return got
        print(f"[warn] {rel} sha256 mismatch ({got[:12]} != {expected_sha[:12]}), re-downloading", flush=True)
        dst.unlink()

    part = dst.with_suffix(dst.suffix + ".part")
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("curl is required to download assets cleanly with resume support")

    last_err = ""
    for url in candidate_urls(rel, source):
        if part.exists() and part.stat().st_size == expected_size:
            got = sha256_file(part)
            if expected_sha is None or got == expected_sha:
                os.replace(part, dst)
                print(f"[done] {rel} (promoted complete .part, sha256={got[:12]}...)", flush=True)
                return got
            part.unlink(missing_ok=True)
        print(f"[get]  {rel} ({expected_size / (1024**3):.3f} GiB) <- {url}", flush=True)
        if part.exists() and part.stat().st_size > expected_size:
            part.unlink()
        cmd = [
            curl_bin, "-fsSL",
            "--retry", "6",
            "--retry-delay", "3",
            "--connect-timeout", "20",
            "--speed-time", "60",
            "--speed-limit", "10240",
            "-C", "-",
            "-o", str(part),
            url,
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and part.exists() and part.stat().st_size == expected_size:
            got = sha256_file(part)
            if expected_sha is not None and got != expected_sha:
                last_err = f"{url}: sha256 mismatch {got} != {expected_sha}"
                part.unlink(missing_ok=True)
                print(f"[warn] {last_err}", flush=True)
                continue
            os.replace(part, dst)
            print(f"[done] {rel} ({expected_size / (1024**3):.3f} GiB, sha256={got[:12]}...)", flush=True)
            return got
        sz = part.stat().st_size if part.exists() else 0
        last_err = f"{url}: curl rc={res.returncode}, bytes={sz}/{expected_size}"
        print(f"[warn] {last_err}", flush=True)
        if res.returncode in (22, 33, 36) or sz > expected_size:
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {rel}: {last_err}")


TEXT_LENS_PATTERN = [128, 192, 256, 352, 144, 208, 288, 384]


def _make_structured_latent(sample_idx: int, t_lat: int, h_lat: int, w_lat: int):
    import torch
    import torch.nn.functional as F
    g = torch.Generator(device="cpu").manual_seed(20260701 + sample_idx * 9973)
    # Mix smooth spatio-temporal coarse structure (real Wan VAE latent correlation) + fine detail, unit normalized.
    ct = max(2, (t_lat + 2) // 3)
    ch = max(4, h_lat // 4)
    cw = max(4, w_lat // 4)
    coarse = torch.randn((1, 16, ct, ch, cw), generator=g, dtype=torch.float32)
    coarse_up = F.interpolate(coarse, size=(t_lat, h_lat, w_lat), mode="trilinear", align_corners=False)[0]
    mt = max(2, (t_lat + 1) // 2)
    mh = max(8, h_lat // 2)
    mw = max(8, w_lat // 2)
    mid = torch.randn((1, 16, mt, mh, mw), generator=g, dtype=torch.float32)
    mid_up = F.interpolate(mid, size=(t_lat, h_lat, w_lat), mode="trilinear", align_corners=False)[0]
    fine = torch.randn((16, t_lat, h_lat, w_lat), generator=g, dtype=torch.float32)
    x = 0.55 * coarse_up + 0.30 * mid_up + 0.45 * fine
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)
    x = (x - mean) / std
    return x.to(torch.bfloat16).contiguous()


def _make_structured_context(sample_idx: int, text_len: int, text_dim: int = 2560):
    import torch
    g = torch.Generator(device="cpu").manual_seed(30370809 + sample_idx * 7919)
    # Realistic variable-spectrum conditioning (RMSNorm at LingBotVideoTextEmbedder entry normalizes scale).
    topic = torch.randn((1, text_dim), generator=g, dtype=torch.float32)
    pos = torch.linspace(0.0, 2.0 * math.pi, text_len, dtype=torch.float32).unsqueeze(1)
    basis_w = torch.randn((8, text_dim), generator=g, dtype=torch.float32) / math.sqrt(8.0)
    freqs = torch.arange(1, 9, dtype=torch.float32).unsqueeze(0)
    phases = torch.rand((1, 8), generator=g, dtype=torch.float32) * (2.0 * math.pi)
    smooth = torch.sin(pos * freqs + phases) @ basis_w
    tok = torch.randn((text_len, text_dim), generator=g, dtype=torch.float32)
    ctx = 0.35 * topic + 0.45 * smooth + 0.85 * tok
    return ctx.to(torch.bfloat16).contiguous()


def write_dataset_splits(data_dir: Path) -> list[str]:
    from safetensors.torch import save_file
    data_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        # (split_name, start_idx, num_steps, gbs, long_shape, short_shape)
        # Intentionally ordered [long, long, long, long, short, short, short, short] per step
        # to expose real 2.17x video token-count imbalance under naive contiguous rank sharding.
        ("record", 0, 3, 8, (49, 480, 832), (21, 480, 832)),
        ("timing", 24, 5, 8, (49, 480, 832), (21, 480, 832)),
        ("smoke", 64, 1, 4, (9, 256, 384), (5, 256, 384)),
        ("fixture", 68, 1, 8, (49, 480, 832), (21, 480, 832)),
    ]
    rels: list[str] = []
    for name, start_idx, nsteps, gbs, long_s, short_s in specs:
        meta_rows = []
        tensors = {}
        half = gbs // 2
        for step in range(nsteps):
            for slot in range(gbs):
                sid = start_idx + step * gbs + slot
                nf, h, w = long_s if slot < half else short_s
                t_lat = (nf - 1) // 4 + 1
                h_lat = h // 8
                w_lat = w // 8
                tlen = TEXT_LENS_PATTERN[(sid + step * 3) % len(TEXT_LENS_PATTERN)]
                if name == "smoke":
                    tlen = min(tlen, 96)
                lk = f"s{sid}_latent"
                ck = f"s{sid}_context"
                tensors[lk] = _make_structured_latent(sid, t_lat, h_lat, w_lat)
                tensors[ck] = _make_structured_context(sid, tlen, 2560)
                meta_rows.append({
                    "sample_idx": sid,
                    "num_frames": nf,
                    "height": h,
                    "width": w,
                    "latent_shape": [16, t_lat, h_lat, w_lat],
                    "text_len": tlen,
                    "text_dim": 2560,
                    "video_tokens": t_lat * (h // 16) * (w // 16),
                    "latent_key": lk,
                    "context_key": ck,
                    "shard": f"{name}.safetensors",
                })
        st_path = data_dir / f"{name}.safetensors"
        tmp_st = data_dir / f".{name}.safetensors.tmp"
        save_file(tensors, str(tmp_st), metadata={"split": name, "schema": "lingbot-moe-sft-data@1"})
        os.replace(tmp_st, st_path)
        meta_path = data_dir / f"{name}_meta.json"
        meta_path.write_text(json.dumps(meta_rows, indent=2) + "\n", encoding="utf-8")
        print(f"[data] {name}: {len(meta_rows)} samples, {st_path.stat().st_size / (1024**2):.2f} MiB", flush=True)
        rels.extend([f"data/{name}.safetensors", f"data/{name}_meta.json"])
    return sorted(rels)


DATA_FILES = [
    "data/fixture.safetensors",
    "data/fixture_meta.json",
    "data/record.safetensors",
    "data/record_meta.json",
    "data/smoke.safetensors",
    "data/smoke_meta.json",
    "data/timing.safetensors",
    "data/timing_meta.json",
]


def build_manifest(root: Path, precomputed: dict[str, str] | None = None) -> dict:
    model_dir = root / "lingbot"
    files_meta: list[dict] = []
    cache = precomputed or {}
    for rel, expected_size, expected_sha in REQUIRED_FILES:
        p = model_dir / rel
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"Missing required asset file: {p}")
        sz = p.stat().st_size
        if sz != expected_size:
            raise ValueError(f"Size mismatch for {p}: got {sz}, expected {expected_size}")
        digest = cache.get(rel) or sha256_file(p)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {p}: got {digest}, expected {expected_sha}")
        files_meta.append({"path": f"lingbot/{rel}", "bytes": sz, "sha256": digest})

    for drel in DATA_FILES:
        p = root / drel
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"Missing frozen data split file: {p}")
        files_meta.append({"path": drel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    files_meta.sort(key=lambda x: x["path"])
    return {
        "schema": "researchboost-lingbot-video-moe-assets@1",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "model_license": MODEL_LICENSE,
        "file_count": len(files_meta),
        "total_bytes": sum(f["bytes"] for f in files_meta),
        "files": files_meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Asset root directory (e.g. var/assets/lingbot_video_moe)")
    ap.add_argument("--source", choices=("auto", "modelscope", "hf-mirror", "hf"), default="auto")
    ap.add_argument("--workers", type=int, default=4, help="Parallel file downloads (default: 4)")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--weights-only", action="store_true", help="Only fetch and verify the 18 model files")
    mode_grp.add_argument("--data-only", action="store_true", help="Only build frozen data splits and manifest.json")
    mode_grp.add_argument("--offline", action="store_true", help="Verify all 26 asset files against manifest.json")
    args = ap.parse_args()

    root = args.out.resolve()
    if args.offline:
        mpath = root / "manifest.json"
        if not mpath.is_file():
            raise SystemExit(f"[error] missing {mpath}")
        expected = json.loads(mpath.read_text(encoding="utf-8"))
        actual = build_manifest(root)
        if expected.get("files") != actual.get("files"):
            raise SystemExit("[error] asset manifest SHA-256 verification FAILED")
        print(f"[ok] verified {actual['file_count']} files ({actual['total_bytes'] / (1024**3):.3f} GiB)")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    if not args.data_only:
        small = [item for item in REQUIRED_FILES if item[1] < 10_000_000]
        large = [item for item in REQUIRED_FILES if item[1] >= 10_000_000]
        for rel, sz, lfs_sha in small:
            digests[rel] = download_one(root / "lingbot" / rel, rel, sz, lfs_sha, args.source)
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = {
                ex.submit(download_one, root / "lingbot" / rel, rel, sz, lfs_sha, args.source): rel
                for rel, sz, lfs_sha in large
            }
            for fut in as_completed(futs):
                rel = futs[fut]
                digests[rel] = fut.result()
        if args.weights_only:
            print(f"[ok] all {len(REQUIRED_FILES)} model files downloaded and SHA-256 verified", flush=True)
            for rel, sz, _ in REQUIRED_FILES:
                print(f"  {rel}: ({sz}, {digests[rel]!r})")
            return 0

    write_dataset_splits(root / "data")
    # Reuse digests cached during download (or verify in parallel across 4 threads on --data-only).
    if not digests:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(sha256_file, root / "lingbot" / rel): rel for rel, _, _ in REQUIRED_FILES}
            for fut in as_completed(futs):
                digests[futs[fut]] = fut.result()
    manifest = build_manifest(root, precomputed=digests)
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (root / "manifest.json").write_text(manifest_text, encoding="utf-8")
    sums = "".join(f"{f['sha256']}  {f['path']}\n" for f in manifest["files"])
    (root / "SHA256SUMS").write_text(sums, encoding="utf-8")
    mhash = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    print(
        f"[READY] lingbot_video_moe assets verified: {manifest['file_count']} files, "
        f"{manifest['total_bytes'] / (1024**3):.3f} GiB, manifest sha256={mhash}",
        flush=True,
    )
    print("PINNED_JSON:" + json.dumps({f["path"]: [f["bytes"], f["sha256"]] for f in manifest["files"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
