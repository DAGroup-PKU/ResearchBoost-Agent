#!/usr/bin/env python3
"""Download and SHA-256 verify offline assets for researchboost/flux2_opd.

Fetches the 16 required Apache-2.0 files (~14.73 GiB) from
`black-forest-labs/FLUX.2-klein-base-4B` pinned at revision
`a3b4f4849157f664bdbc776fd7453c2783562f4d` (skipping the duplicate root
single-file checkpoint and unused VAE), tries mirrors in order
(ModelScope -> hf-mirror -> huggingface), verifies exact byte sizes and LFS
SHA-256 digests, writes deterministic disjoint prompt splits, and emits
`manifest.json` + `SHA256SUMS`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL_REPO = "black-forest-labs/FLUX.2-klein-base-4B"
MODEL_REV = "a3b4f4849157f664bdbc776fd7453c2783562f4d"
MODEL_LICENSE = "apache-2.0"

# (relative_path, exact_bytes, lfs_sha256_or_none)
REQUIRED_FILES: list[tuple[str, int, str | None]] = [
    ("LICENSE.md", 9584, None),
    ("model_index.json", 422, None),
    ("transformer/config.json", 531, None),
    (
        "transformer/diffusion_pytorch_model.safetensors",
        7751109744,
        "e109674697ffa1a3983126e32512f5428a9442bd8df59f9c95566ee90a473bb6",
    ),
    ("text_encoder/config.json", 1536, None),
    ("text_encoder/generation_config.json", 214, None),
    (
        "text_encoder/model-00001-of-00002.safetensors",
        4967215360,
        "8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea",
    ),
    (
        "text_encoder/model-00002-of-00002.safetensors",
        3077766632,
        "82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07",
    ),
    ("text_encoder/model.safetensors.index.json", 32855, None),
    ("tokenizer/added_tokens.json", 707, None),
    ("tokenizer/chat_template.jinja", 4168, None),
    ("tokenizer/merges.txt", 1671853, None),
    ("tokenizer/special_tokens_map.json", 613, None),
    (
        "tokenizer/tokenizer.json",
        11422654,
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    ("tokenizer/tokenizer_config.json", 5404, None),
    ("tokenizer/vocab.json", 2776833, None),
]

# 64 unique, open-domain prompts with mixed lengths (short to detailed descriptive scenes).
# Split disjointly: record [0:16], timing [16:56], smoke [56:64].
PROMPTS: list[str] = [
    # record [0:16] (2 global steps x 8 prompts/step)
    "A sunlit alpine meadow after morning rain with snow-dusted granite peaks rising through drifting clouds, captured on medium-format film with crisp foreground wildflowers and soft atmospheric haze.",
    "Ceramic espresso cup on dark walnut table, dramatic morning side light.",
    "Wide architectural photograph of a minimalist concrete coastal museum cantilevered over dark churning basalt tide pools at overcast blue hour, warm interior gallery illumination reflecting on wet glass and stone walkways.",
    "Red fox pausing on a snowy birch forest trail, shallow depth of field.",
    "Overhead editorial studio photo of an artisan watchmaker's oak workbench scattered with brass gears, jeweled balance wheels, fine steel tweezers, leather straps, magnifying loupe, and hand-drawn mechanical blueprints under warm tungsten task lighting.",
    "Steam locomotive crossing a stone viaduct in autumn valley fog.",
    "Macro close-up of iridescent dew droplets clinging to a coiled green fern frond in a temperate rainforest, emerald bokeh background dappled with filtered golden sunlight piercing the high cedar canopy.",
    "Vintage turquoise bicycle leaned against a weathered ochre plaster wall in Lisbon.",
    "A bustling Kyoto backstreet alley at dusk following a light drizzle, hand-painted paper lanterns glowing amber and vermilion above glistening cobblestones, cedar lattice facades, parked umbrellas, and steaming ramen stall curtains.",
    "Sailboat gliding across glassy pink twilight water near a distant lighthouse.",
    "High-detail isometric cutaway diorama of a sunlit botanical greenhouse filled with terraced terracotta pots, spiral cast-iron staircase, koi fountain basin, brass misting pipes, hanging orchids, and tiny propagation trays.",
    "Astronaut boots pressing sharp tracks into pale grey lunar regolith under stark shadows.",
    "Portrait of an elderly potter shaping wet stoneware clay on a spinning kick wheel beside tall open barn doors, fine terracotta dust catching shafts of late afternoon sun, natural candid documentary framing.",
    "Glass prism splitting a narrow white sunbeam into a clean spectrum across linen cloth.",
    "Aerial top-down drone shot of braided turquoise glacial rivers weaving across jet-black volcanic sand plains in Iceland, intricate mineral deltas streaked with bright yellow sulfur deposits and crisp white gravel bars.",
    "Freshly baked sourdough loaf sliced open on a dusted maple cutting board.",
    # timing [16:56] (5 global steps x 8 prompts/step: steps 0..1 warmup, 2..4 timed)
    "An expansive desert observatory complex perched atop a red sandstone mesa beneath a crisp twilight sky transitioning from burnt tangerine to indigo, twin brushed-aluminum domes reflecting the faint glow of the rising crescent moon.",
    "Blue morpho butterfly resting with half-open wings on mossy bark.",
    "Cinematic interior of a vaulted historic university library lined with three tiers of carved mahogany bookshelves, brass banker lamps casting soft pools of green-tinted light onto long leather-inlaid reading tables and rolling oak ladders.",
    "Copper kettle steaming on a cast-iron wood stove in a rustic cabin.",
    "Underwater wide-angle photograph inside a sunlit cenote limestone cavern, razor-sharp turquoise sunbeams descending past submerged cypress roots, drifting lime-green lily pads, and shimmering clouds of tiny silver fish.",
    "Origami crane folded from indigo marbled paper beside a calligraphy brush.",
    "Stormy North Atlantic ocean waves crashing violently against a jagged black sea stack beneath towering charcoal cumulonimbus clouds, bright sliver of sunlit seafoam bursting horizontally across the dark horizon.",
    "Stack of antique cloth-bound travel atlases tied with frayed hemp twine.",
    "Street-level documentary shot of a vibrant outdoor spice market in Marrakech, tall conical mounds of crimson paprika, golden turmeric, saffron threads, and dusty sumac displayed in hammered brass bowls beneath woven reed shading.",
    "Golden retriever shaking off river spray frozen at high shutter speed.",
    "Detailed botanical watercolor-style scientific illustration of a flowering pomegranate branch showing whole glossy fruit, cross-section packed with ruby arils, serrated leaves, scarlet blossoms, and fine graphite proportion notes on aged cotton paper.",
    "Lone cedar torii gate standing knee-deep in calm misty mountain lake water.",
    "Night long-exposure photograph of sweeping amber and ruby headlight ribbons curving along a high-elevation Swiss mountain switchback pass framed by rocky silhouettes and pinpoint stars in clear cold air.",
    "Freshly picked heirloom tomatoes glistening inside a woven willow basket.",
    "Industrial heritage photograph inside a vast restored brick textile mill converted into a sunlit robotics prototyping lab, overhead yellow gantry crane, aluminum extrusion frames, oscilloscopes, soldering stations, and polished concrete floors.",
    "Great horned owl perched silently on a frost-rimmed pine limb at dawn.",
    "Serene Japanese dry rock garden with freshly raked white gravel waves encircling three weathered moss-capped basalt boulders, framed by sliding shoji doors and deep crimson maple branches leaning over a low veranda.",
    "Cast-bronze compass resting on a folded nautical depth chart beside brass dividers.",
    "Dramatic low-angle photograph looking straight up through a soaring grove of coastal redwood giants wrapped in drifting silver sea fog, pale shafts of noon light filtering downward across fluted reddish-brown bark.",
    "Hand-thrown matte celadon teapot pouring pale green sencha into a shallow cup.",
    "Minimalist architectural courtyard in Oaxaca bathed in crisp midday geometry, terracotta stucco walls meeting sharp cobalt shadows, a single sculptural prickly pear cactus rising from raked river pebbles beside a narrow reflecting channel.",
    "Snowy white arctic hare curled tightly beside wind-carved sastrugi drifts.",
    "Vibrant harbor scene in Bergen showing rows of gabled wooden wharves painted mustard, rust red, and pale cream mirrored cleanly across still fjord water under low silvery Nordic spring clouds and tethered fishing trawlers.",
    "Black vinyl record spinning beneath a brushed-aluminum turntable tonearm.",
    "Close-up editorial photograph of handmade pasta ribbons drying over thin beechwood dowels in a flour-dusted sunlit kitchen, bowls of semolina, fresh basil sprigs, and rustic linen towels layered gently in the background.",
    "Hot air balloons drifting peacefully over sculpted limestone fairy chimneys at sunrise.",
    "Macro mineral photograph of interlocking transparent quartz crystals shot through with fine golden rutile needles on a dark slate matrix, crisp specular edge highlights and subtle internal prismatic refraction.",
    "Weathered cedar fishing pier disappearing straight into dense morning harbor mist.",
    "Cozy Scandinavian woodworking studio filled with neatly racked hand planes, brass-backed dovetail saws, pale curled birch shavings heaped beneath a stout vise workbench, and frosted casement windows overlooking dark spruce trees.",
    "Monarch butterflies clustered thickly on eucalyptus leaves in soft gold dusk.",
    "Expansive golden terraced rice paddies carved down steep misty Yunnan hillsides at dawn, flooded mirror basins glowing soft peach, lavender, and bronze while wisps of low cloud cling to ridge-line villages.",
    "Stainless-steel French press beside roasted coffee beans on dark basalt slab.",
    "Atmospheric film still of a quiet glass-roofed Parisian metro station platform during late evening rain, wet tiled arches reflecting warm sodium lamps, empty green slatted benches, and blurred motion of a departing train.",
    "Emperor penguin chick standing upright between its parent's snowy feet.",
    "Richly textured flat-lay of oil painting supplies on a heavily encrusted birch palette, squeezed lead-style tubes of ultramarine, burnt sienna, and titanium white, hog-bristle filbert brushes, glass linseed oil jar, and stretched raw linen.",
    "Crescent sand dunes rippling across pale alabaster gypsum plains under twilight shadows.",
    "Wide panoramic photograph of a sunlit lavender valley in Provence stretching toward pale limestone hills, crisp parallel rows blooming deep violet beside a weathered stone shepherd hut and gnarled solitary olive tree.",
    "Brushed-brass metronome ticking steadily atop polished ebony piano keys.",
    "Editorial architectural shot inside a restored Victorian glass palm house after watering, mist rising between towering tropical ferns, arched white wrought-iron ribs, octagonal mosaic tiles, and bright diffused skylight.",
    "Snowy pine cone dusted with fresh frost resting on dark split cedar firewood.",
    # smoke [56:64] (2 smoke steps x 4 prompts/step)
    "Compact stone lighthouse perched on a grassy sea cliff under bright cumulus clouds.",
    "Glass bowl of green grapes on sunlit travertine countertop, crisp shadows.",
    "Narrow wooden footbridge arching over a clear pebble brook bordered by mossy ferns and fallen maple leaves.",
    "Row of colorful glazed ceramic bowls drying along a rough cedar shelf.",
    "Quiet snow-blanketed pine clearing lit by pale rose alpenglow on the distant ridge.",
    "Brass telescope aimed toward a starry indigo horizon from a wooden balcony.",
    "Close-up of rippled wet beach sand reflecting soft gold clouds after low tide.",
    "Open sketchbook filled with loose ink mountain drawings beside a fountain pen.",
]
assert len(PROMPTS) == 64 and len(set(PROMPTS)) == 64, "PROMPTS must hold 64 unique captions"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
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


def download_one(dst: Path, rel: str, expected_size: int, expected_sha: str | None, source: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == expected_size:
        if expected_sha is None:
            print(f"[skip] {rel} ({expected_size} bytes)", flush=True)
            return
        got = sha256_file(dst)
        if got == expected_sha:
            print(f"[ok]   {rel} ({expected_size} bytes, sha256={got[:12]}...)", flush=True)
            return
        print(f"[warn] {rel} sha256 mismatch ({got[:12]} != {expected_sha[:12]}), re-downloading", flush=True)
        dst.unlink()

    part = dst.with_suffix(dst.suffix + ".part")
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("curl is required to download assets cleanly with resume support")

    last_err = ""
    for url in candidate_urls(rel, source):
        print(f"[get]  {rel} ({expected_size / (1024**3):.3f} GiB) <- {url}", flush=True)
        # If .part is somehow larger than target, discard it first.
        if part.exists() and part.stat().st_size > expected_size:
            part.unlink()
        cmd = [
            curl_bin,
            "-fSL",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "20",
            "--speed-time",
            "45",
            "--speed-limit",
            "10240",
            "-C",
            "-",
            "-o",
            str(part),
            url,
        ]
        if expected_size >= 100 * 1024 * 1024:
            cmd.insert(2, "--progress-bar")
        else:
            cmd.insert(2, "-sS")
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and part.exists() and part.stat().st_size == expected_size:
            if expected_sha is not None:
                got = sha256_file(part)
                if got != expected_sha:
                    last_err = f"{url}: sha256 mismatch {got} != {expected_sha}"
                    part.unlink(missing_ok=True)
                    print(f"[warn] {last_err}", flush=True)
                    continue
            os.replace(part, dst)
            print(f"[done] {rel}", flush=True)
            return
        sz = part.stat().st_size if part.exists() else 0
        last_err = f"{url}: curl rc={res.returncode}, bytes={sz}/{expected_size}"
        print(f"[warn] {last_err}", flush=True)
        # Only discard partial file on HTTP client error (22) or size overshoot; keep on dropped stream.
        if res.returncode == 22 or sz > expected_size:
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {rel}: {last_err}")


def write_prompt_splits(prompts_dir: Path) -> list[Path]:
    prompts_dir.mkdir(parents=True, exist_ok=True)

    def build_records(indices: list[int], smoke: bool) -> list[dict]:
        rows = []
        for pos, pid in enumerate(indices):
            if smoke:
                h, w = (512, 512) if (pos % 2 == 0) else (512, 768)
            else:
                # Even: 1024x1024 (4096 latent tokens, matches dynamic_shift_len=4096)
                # Odd:  512x768   (1536 latent tokens, creates intentional 2.67x imbalance under naive split)
                h, w = (1024, 1024) if (pos % 2 == 0) else (512, 768)
            rows.append({"prompt_idx": pid, "prompt": PROMPTS[pid], "height": h, "width": w})
        return rows

    splits = {
        "record_prompts.json": build_records(list(range(0, 16)), smoke=False),
        "timing_prompts.json": build_records(list(range(16, 56)), smoke=False),
        "smoke_prompts.json": build_records(list(range(56, 64)), smoke=True),
    }
    written = []
    for name, rows in splits.items():
        p = prompts_dir / name
        p.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(p)
    return written


def build_manifest(root: Path, offline: bool) -> dict:
    model_dir = root / "flux2"
    prompts_dir = root / "prompts"
    if not offline:
        write_prompt_splits(prompts_dir)

    files_meta: list[dict] = []
    for rel, expected_size, expected_sha in REQUIRED_FILES:
        p = model_dir / rel
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"Missing required asset file: {p}")
        sz = p.stat().st_size
        if sz != expected_size:
            raise ValueError(f"Size mismatch for {p}: got {sz}, expected {expected_size}")
        digest = sha256_file(p)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {p}: got {digest}, expected {expected_sha}")
        files_meta.append({"path": f"flux2/{rel}", "bytes": sz, "sha256": digest})

    for name in ("record_prompts.json", "timing_prompts.json", "smoke_prompts.json"):
        p = prompts_dir / name
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"Missing prompt split: {p}")
        files_meta.append({"path": f"prompts/{name}", "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    files_meta.sort(key=lambda x: x["path"])
    manifest = {
        "schema": "researchboost-flux2-opd-assets@1",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "model_license": MODEL_LICENSE,
        "file_count": len(files_meta),
        "total_bytes": sum(f["bytes"] for f in files_meta),
        "files": files_meta,
    }
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Asset root directory (e.g. var/assets/flux2_opd)")
    ap.add_argument(
        "--source",
        choices=("auto", "modelscope", "hf-mirror", "hf"),
        default="auto",
        help="Preferred download source (default: auto = modelscope -> hf-mirror -> hf)",
    )
    ap.add_argument("--offline", action="store_true", help="Verify existing files against manifest without downloading")
    args = ap.parse_args()

    root = args.out.resolve()
    if args.offline:
        mpath = root / "manifest.json"
        if not mpath.is_file():
            raise SystemExit(f"[error] missing {mpath}")
        expected = json.loads(mpath.read_text(encoding="utf-8"))
        actual = build_manifest(root, offline=True)
        if expected.get("files") != actual.get("files"):
            raise SystemExit("[error] asset manifest SHA-256 verification FAILED")
        print(f"[ok] verified {actual['file_count']} files ({actual['total_bytes'] / (1024**3):.3f} GiB)")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    for rel, sz, lfs_sha in REQUIRED_FILES:
        download_one(root / "flux2" / rel, rel, sz, lfs_sha, args.source)

    manifest = build_manifest(root, offline=False)
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (root / "manifest.json").write_text(manifest_text, encoding="utf-8")
    sums = "".join(f"{f['sha256']}  {f['path']}\n" for f in manifest["files"])
    (root / "SHA256SUMS").write_text(sums, encoding="utf-8")
    mhash = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    print(
        f"[READY] flux2_opd assets verified: {manifest['file_count']} files, "
        f"{manifest['total_bytes'] / (1024**3):.3f} GiB, manifest sha256={mhash}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
