#!/usr/bin/env python3
"""Download, precompute prompt embeddings, and SHA-256 verify offline assets for
researchboost/anyflow2_h3_t2va.

Runtime bundle (`--out`, default `$RESEARCHBOOST_ASSETS_ROOT/anyflow2_h3_t2va`, ~62.5 GiB):
  - `h3/`: 22 pinned files (61.729 GiB) from `MiniMaxAI/MiniMax-H3` @
    `12253298adb81e36757eabebb81d2ba1c0cc70cc` (`transformer/`, `scheduler/`,
    `audio_scheduler/`, `vae/config.json`, `model_index.json`, `LICENSE`, `README.md`).
  - `data/`: 4 disjoint deterministic precomputed Qwen3-VL layer-50 prompt embedding splits
    (`record`, `timing`, `fixture`, `smoke`) + `prompts.json`.
  - `manifest.json`: SHA-256 inventory of the runtime bundle.

Text-encoder cache (`--text-encoder-dir`, default `<out>_text_encoder`, 62.166 GiB):
  - 34 pinned files (`text_encoder/`, `tokenizer/`, `processor/`), kept outside the container
    `:ro` runtime mount so it can be preserved on host disk for reuse without bloating or
    exposing raw encoder files during benchmark trials.

License notice: MiniMax-H3 weights are distributed under the MiniMax H3 Community License
Agreement (2026-08-02, ungated, with territorial restrictions in Section I.5 excluding the
EU, UK, Republic of Korea, and USA). Do not redistribute model weights.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HF_REPO = "MiniMaxAI/MiniMax-H3"
MODELSCOPE_REPO = "MiniMax/MiniMax-H3"
MODEL_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
MODEL_LICENSE = "minimax-h3-community-license-agreement"
TEXT_ENCODER_LAYER = 50
DATASET_REPO = "dc-ai/AnyFlow2-Dataset"
DATASET_REV = "0a76141ae1e9"

# (relative_path, exact_bytes, sha256)
MODEL_FILES: list[tuple[str, int, str]] = [
    [
        "LICENSE",
        17604,
        "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"
    ],
    [
        "README.md",
        38489,
        "059f4722e2e9331c8c128fd9b11e53e5afab8c002076329cfff1a12c6b3b8f2e"
    ],
    [
        "audio_scheduler/scheduler_config.json",
        96,
        "804780f7133477067bd6bbfbc02dc8b3cf9feeb400f97c08f5b1d5f6cbab3840"
    ],
    [
        "model_index.json",
        2936,
        "5a587fe13b2371427415ac892463142683aefcd8d322e274a3a095eac37ac7d2"
    ],
    [
        "scheduler/scheduler_config.json",
        97,
        "8fa6c3aa70dc9e691e1a6df899fd1b6f75f70481a27cee6e18a303817075c304"
    ],
    [
        "transformer/config.json",
        546,
        "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae"
    ],
    [
        "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
        4825958704,
        "2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028"
    ],
    [
        "transformer/diffusion_pytorch_model-00002-of-00014.safetensors",
        4702158032,
        "2c4d362eddd2802180ac9c744849eb9ba8d9c8b984bdf9822cb02ed004b29184"
    ],
    [
        "transformer/diffusion_pytorch_model-00003-of-00014.safetensors",
        4933368192,
        "949c5aafbbfa5654da730a6a7fafd75adb164d0857b095a30e8bb6d390887d69"
    ],
    [
        "transformer/diffusion_pytorch_model-00004-of-00014.safetensors",
        4567069608,
        "eef7616790105ee839766bb2027203bf2c0d87c6aa038dca84145a8675f5ce28"
    ],
    [
        "transformer/diffusion_pytorch_model-00005-of-00014.safetensors",
        4702158080,
        "43fdf42d638e8bc6745f713fae80c93bb301807a1a5ae7249344ce28e202a494"
    ],
    [
        "transformer/diffusion_pytorch_model-00006-of-00014.safetensors",
        4933368232,
        "6442510b34d173653f0cce5c964b935395a8f7accf0b9cc0aa31aec59805239d"
    ],
    [
        "transformer/diffusion_pytorch_model-00007-of-00014.safetensors",
        4567069608,
        "29f48f535c91dac76496ca821eeb16ca24bc4caf3f0cae8b920a89b1f966da6d"
    ],
    [
        "transformer/diffusion_pytorch_model-00008-of-00014.safetensors",
        4702158080,
        "c711b096c764bd60f0b8b6ad49518bfab6d614fb788c725add8741c0674a4cd8"
    ],
    [
        "transformer/diffusion_pytorch_model-00009-of-00014.safetensors",
        4933368232,
        "44428defe3976cbb87635ad200b958199e739986697cd29fdf27aeb7294b5944"
    ],
    [
        "transformer/diffusion_pytorch_model-00010-of-00014.safetensors",
        4567069608,
        "3d44939c374c9da382e9c6877e1946adf7b84e08c7a881c068f228d6849411c9"
    ],
    [
        "transformer/diffusion_pytorch_model-00011-of-00014.safetensors",
        4702158080,
        "224d24430b58127a5577721084e0e704a0e74ec96dd7c35bc6fc0994ebd87c33"
    ],
    [
        "transformer/diffusion_pytorch_model-00012-of-00014.safetensors",
        4933368232,
        "48fa2bd8fe134eef565ab2464f1c2589a6657cba0d14283dfc06b532f8961f3c"
    ],
    [
        "transformer/diffusion_pytorch_model-00013-of-00014.safetensors",
        4567069608,
        "be5b4b1809f9d546ffd4b3fcf41e5c1e02b819125caa6bc105c109b04c051bd3"
    ],
    [
        "transformer/diffusion_pytorch_model-00014-of-00014.safetensors",
        4644161920,
        "8fbd5e6c1fb1df7ce988ca90f3d59e7610e465c7517e4b344eda4a214ba4b97d"
    ],
    [
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        64488,
        "ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e"
    ],
    [
        "vae/config.json",
        2011,
        "78f67deec3d63aae807f2bfe7154bc1e26f6372cb20b63265fcbae1b62bb5745"
    ]
]

TEXT_ENCODER_FILES: list[tuple[str, int, str]] = [
    [
        "processor/chat_template.json",
        5499,
        "5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce"
    ],
    [
        "processor/merges.txt",
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    ],
    [
        "processor/preprocessor_config.json",
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"
    ],
    [
        "processor/tokenizer.json",
        7032403,
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
    ],
    [
        "processor/tokenizer_config.json",
        11003,
        "a07e942ac874baa13758de8d1fbdb186683cc03416b5589e1b6671c6b3057c68"
    ],
    [
        "processor/video_preprocessor_config.json",
        385,
        "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"
    ],
    [
        "processor/vocab.json",
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    ],
    [
        "text_encoder/chat_template.json",
        5499,
        "5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce"
    ],
    [
        "text_encoder/config.json",
        1474,
        "d2dd0c60d01b9e195d9447c52da61c7302d28828524914c044d9c6e1b81d0427"
    ],
    [
        "text_encoder/merges.txt",
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    ],
    [
        "text_encoder/model-00001-of-00014.safetensors",
        4932328944,
        "6b9dfbc930e505402ae9d7e5091a9d7d656cda5f34614f01cfe70bfb0cca27cb"
    ],
    [
        "text_encoder/model-00002-of-00014.safetensors",
        4875990528,
        "d8bb44b4ff303fe76fe9e894022fb3dc71b15a2e716592790fe0e3c3e60478fa"
    ],
    [
        "text_encoder/model-00003-of-00014.safetensors",
        4875990552,
        "54f22e8b3168f8dc962fac0d313607ebf52a12b433d4cf3098a0d82d9f042940"
    ],
    [
        "text_encoder/model-00004-of-00014.safetensors",
        4875990584,
        "ad09c74d3c13ee29b5d0d84548fd8a3424a651564eaccd519946c296e59c557f"
    ],
    [
        "text_encoder/model-00005-of-00014.safetensors",
        4875990584,
        "fc993c8a0e2a5b0570f383e1a95dc3a1281d1b224b6f3ee908f4827941e1dfc2"
    ],
    [
        "text_encoder/model-00006-of-00014.safetensors",
        4875990584,
        "82f05620d1f718a90c362b221d6a184ff1a0f53301d706882d3df49695fa1974"
    ],
    [
        "text_encoder/model-00007-of-00014.safetensors",
        4875990584,
        "fb91da8cb01ff4de3eef0eab1c3e769a734b3a1aafc61734068638a0d6c86934"
    ],
    [
        "text_encoder/model-00008-of-00014.safetensors",
        4875990584,
        "431ca56535c8781944ce3801f5eb61c45531e853ecc5846d936ebaf4761b764f"
    ],
    [
        "text_encoder/model-00009-of-00014.safetensors",
        4875990584,
        "3825e3f4302f4d2f7d76aa7430d2ce0864fde6b9e540a5806bf0d8e38e4d9f47"
    ],
    [
        "text_encoder/model-00010-of-00014.safetensors",
        4875990584,
        "aded5a4d1d5e22dbd8b6f79266b6eb88c840411b09527c53917a1419ace22e2f"
    ],
    [
        "text_encoder/model-00011-of-00014.safetensors",
        4875990584,
        "3820ffe8d8d6477f6fe8d614ef3c87abb264ee39accebf43a1507b970d80946f"
    ],
    [
        "text_encoder/model-00012-of-00014.safetensors",
        4875990584,
        "05ad2d08ce71963121c9b03f1d9ec5d7641052f4b23c6c12b80d71065eb8e98e"
    ],
    [
        "text_encoder/model-00013-of-00014.safetensors",
        4875990584,
        "b64f2289871261fdd1abbd3b78bcd66011b341de3dc8eeb2ed1a473ee7c8d95c"
    ],
    [
        "text_encoder/model-00014-of-00014.safetensors",
        3270697008,
        "e45b6c9998c77ee5a6577f9f47bc76416c1d4d387169e50c4c9d3134ea51b13b"
    ],
    [
        "text_encoder/model.safetensors.index.json",
        97831,
        "06c952c569285870b811989b794b9766493e280fb77fbcb957fc4e5fcf25403a"
    ],
    [
        "text_encoder/preprocessor_config.json",
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"
    ],
    [
        "text_encoder/tokenizer.json",
        7032403,
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
    ],
    [
        "text_encoder/tokenizer_config.json",
        11003,
        "a07e942ac874baa13758de8d1fbdb186683cc03416b5589e1b6671c6b3057c68"
    ],
    [
        "text_encoder/video_preprocessor_config.json",
        385,
        "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"
    ],
    [
        "text_encoder/vocab.json",
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    ],
    [
        "tokenizer/merges.txt",
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    ],
    [
        "tokenizer/tokenizer.json",
        7032403,
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
    ],
    [
        "tokenizer/tokenizer_config.json",
        11003,
        "a07e942ac874baa13758de8d1fbdb186683cc03416b5589e1b6671c6b3057c68"
    ],
    [
        "tokenizer/vocab.json",
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    ]
]

# 52 unique, open-domain audio-video prompts spanning diverse scenes, camera moves,
# speech/foley/music cues, and variable prompt lengths (no external prompt download needed
# unless --prompts-json is provided to draw h3_recaption records from AnyFlow2-Dataset).
SPLIT_SPEC = [
    ("record", 0, 16),
    ("timing", 16, 40),
    ("fixture", 40, 48),
    ("smoke", 48, 52),
]

DEFAULT_PROMPTS: list[str] = [
    "A slow tracking shot along a rain-soaked Tokyo alley at dusk; neon signs shimmer in puddles while footsteps splash softly and distant subway trains rumble under gentle steady rainfall.",
    "Close-up of a barista steaming milk beside a gleaming espresso machine in a quiet morning cafe; crisp steam hiss rises, ceramic cups clink lightly, and warm acoustic guitar plays softly in the background.",
    "Aerial drone glide over emerald terraced rice fields at sunrise in Yunnan; low white mist drifts between ridges as roosters crow in the valley and a light breeze rustles wet stalks.",
    "A street cellist in a wool coat bows a melancholic passage beneath a stone railway arch; deep resonant strings echo off damp brick walls while sparse evening traffic passes overhead.",
    "Handheld medium shot inside a sunlit blacksmith workshop; glowing orange steel hits the anvil with sharp ringing hammer strikes, bright sparks scatter across dark stone, and bellows breathe slowly.",
    "Golden-hour wide shot of Atlantic waves crashing onto black basalt sea stacks in Iceland; heavy surf roars and recedes through wet pebbles while seabirds call overhead in gusty wind.",
    "Macro lens study of a campfire kindling at twilight; orange flames lick dry pine logs with sharp rhythmic crackles, rising embers swirl into indigo smoke, and crickets chirp from surrounding woods.",
    "A young violinist practices rapid arpeggios beside tall arched studio windows where dust motes float in amber afternoon light; bow hair bites cleanly on strings with subtle wooden room reverb.",
    "Low-angle shot of an electric commuter train sliding smoothly past a snowy wooden platform in Hokkaido; snow whirls beneath steel wheels accompanied by crisp brake squeal and a gentle departure chime.",
    "Overhead tabletop shot of a chef julienning crisp carrots and tossing scallions into a sizzling carbon-steel wok; rapid rhythmic knife taps transition into a fierce aromatic flame burst and hiss.",
    "Wide panoramic shot of hot-air balloons ascending over Cappadocia valleys at dawn; periodic roaring propane burners flare inside striped nylon envelopes amid calm high-altitude silence.",
    "A golden retriever bolts down a shallow sunlit beach splashing bright arcs of saltwater toward the camera; excited panting, rapid splashes, and rolling shoreline foam fill the lively soundscape.",
    "Slow dolly-in across an antique clockmaker bench crowded with brass gears, loupes, and pendulum springs; layered crisp mechanical ticking interlocks before a small silver chime rings once.",
    "Medium shot of a drummer playing a relaxed brush groove on a snare drum in a dimly lit jazz club; silky metallic sweeps pair with muffled upright bass notes and faint room murmurs.",
    "Time-balanced cinematic pan across a bamboo forest in Arashiyama during a summer breeze; tall green stems sway gently, knocking together with hollow woody clicks beneath whispering high foliage.",
    "A potter centers wet terracotta clay on a spinning electric wheel in a sunlit ceramic studio; steady low motor hum blends with smooth splashing water and soft scraping of wooden ribs.",
    "Close tracking shot of an autumn freight locomotive crossing a rusted steel truss bridge over a foggy river; rhythmic heavy wheel clatter rolls across the canyon followed by a distant deep horn.",
    "A classical pianist presses slow sustained chords on an open grand piano inside a timber concert hall; warm overtones bloom cleanly, felt dampers sigh softly, and rain taps high clerestory glass.",
    "Medium wide shot of lantern-lit wooden rowboats gliding down a narrow Suzhou canal at night; oars dip gently with rhythmic lapping water while distant chatter floats from riverside teahouses.",
    "Macro slow pan across morning dew sliding down broad green lotus leaves; plump silver droplets coalesce and plunge into a still koi pond with crisp hollow plops and soft ripples.",
    "A skateboarder cruises down an empty concrete promenade at sunset and pops a clean ollie over a low curb; fast urethane wheel rumble stops briefly in midair before landing with a crisp wooden snap.",
    "Interior wide shot of a vintage vinyl record store on a rainy afternoon; a brass needle lowers onto a spinning LP with warm crackle before mellow Rhodes electric piano chords fill the room.",
    "Low-angle tracking shot walking through crunchy golden maple leaves in a quiet mountain park; brisk crisp footsteps alternate with woodpecker taps echoing faintly off tall birch trunks.",
    "A baker slides a crusty sourdough boule from a stone deck oven using a long wooden peel; heavy oven hinges clank gently and the blistered golden crust sings with delicate cooling crackles.",
    "Cinematic coastal cliff shot showing a historic white lighthouse sweeping its amber beam through blue fog; steady foghorn blasts roll over deep foaming swells striking jagged granite below.",
    "Close-up of colorful koi swimming beneath drifting cherry blossom petals in a clear temple stream; gentle bubbling brook currents mingle with the periodic hollow knock of a bamboo shishi-odoshi.",
    "A cyclist rides along a wet alpine switchback framed by jagged peaks emerging from clouds; crisp freehub clicks echo between rock walls while tires hiss lightly across glistening asphalt.",
    "Medium shot of a calligrapher grinding an ink stick on black slate and drawing a bold sweeping stroke across textured xuan paper; subtle stone friction gives way to hushed brush whispers.",
    "Night wide shot of a lively night-market noodle stall glowing beneath red paper lanterns; broth boils briskly in steel cauldrons, chopsticks clink, and warm overlapping vendor voices buzz nearby.",
    "Slow push-in on spinning wind turbines lined along rolling Scottish highlands beneath brooding grey clouds; deep periodic aerodynamic whooshes sweep across tall swaying heather in brisk wind.",
    "A glassblower rotates a molten amber vessel at the mouth of a roaring glory-hole furnace; steady muffled flame rush accompanies light metallic shears shaping the glowing translucent rim.",
    "Underwater sunlit shot drifting beside a green sea turtle gliding lazily above a bustling coral reef; muted low water surge blends with faint snapping-shrimp clicks across bright turquoise water.",
    "Medium shot of a wooden sailboat cutting briskly across sparkling afternoon bay water; taut canvas snaps sharply in fresh gusts while foamy bow spray rushes loudly past the varnished hull.",
    "Close-up of thick espresso pouring from a naked portafilter into a warmed glass demitasse; rich pump hum softens into a silky trickle as tiger-striped crema swirls upward in golden side light.",
    "Wide desert twilight shot as warm sand snakes softly across sharp red dunes beneath the first stars; dry sweeping gusts hiss quietly across rippled crests with serene open-air spaciousness.",
    "A luthier shaves delicate curls of pale spruce from an acoustic guitar soundboard using a tiny brass hand plane; crisp rhythmic scraping pulses inside a quiet sawdust-lit timber attic.",
    "Slow tilt down a cascading forest waterfall tumbling through moss-covered basalt ledges into a misty emerald pool; full roaring white water dominates with shimmering high spray drizzle.",
    "Evening street-corner shot of a tram turning gracefully across wet cobblestone rails in Lisbon; iron wheels sing lightly along curved track before a bright metallic warning bell rings twice.",
    "Close-up of rain streaming in glistening trails across a night bus window while city bokeh blurs in red and amber; steady low engine purr pairs with rhythmic rubber windshield wiper sweeps.",
    "A traditional taiko drummer strikes a slow building pulse on a massive stretched-hide drum in a shadowed courtyard; taut wooden rim clicks yield to thunderous deep chest-rattling beats.",
    "Mid-shot of crisp popcorn kernels bursting rapidly inside a glass-lidded copper pot over a blue gas flame; light sizzling oil builds into cheerful rapid overlapping pops echoing in a home kitchen.",
    "Slow dolly along rows of ancient leather-bound shelves inside a quiet vaulted university library; muffled distant footsteps cross parquet flooring as someone softly turns thick parchment pages.",
    "Golden-hour meadow shot of honeybees hovering among bright swaying lavender rows in Provence; warm continuous wing buzz drifts smoothly stereo left to right under faint chirping swallows.",
    "A surfer paddles calmly through glassy pastel dawn swell and kicks up droplets as a smooth wave crests nearby; measured rhythmic hand strokes meet gentle hollow curling surf.",
    "Close-up of cast-iron wind chimes painted indigo swaying on a wooden veranda overlooking green summer hills; delicate crystalline high tones shimmer irregularly as soft afternoon breezes rise.",
    "Wide interior shot of a misty geothermal hot spring steaming into crisp winter pine air at sunrise; steady tranquil trickle from a cedar spout drops onto calm rippling mineral water.",
    "Medium shot of a street photographer advancing film and tripping the shutter of a silver rangefinder at a crosswalk; crisp metallic shutter click and winding lever zip cut through light urban ambience.",
    "Tracking shot across a sunlit wheat field rippling like amber waves before an approaching summer storm; rushing dry grain sweeps warmly while a low gentle thunderclap rolls along the horizon.",
    "A chef torches golden caster sugar atop a chilled ceramic ramekin of creme brulee; focused sharp butane roar crackles gently as glossy amber caramel bubbles smoothly under bright kitchen light.",
    "Calm dockside view of bobbing wooden fishing boats moored beside weathered pilings at low tide; soft creaking hemp ropes alternate with rhythmic gentle slaps of harbor water and distant gulls.",
    "Close-up of snow falling steadily onto a glowing wrought-iron park lamppost at midnight; hushed muffled winter stillness carries soft crunching footsteps passing gently along the frosted path.",
    "Wide sunrise shot of a serene glass-like mountain lake reflecting snow-dusted granite spires; crisp morning loon calls ripple faintly across calm water bordered by fragrant swaying pines.",
]
assert len(DEFAULT_PROMPTS) == 52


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
    ms = f"https://modelscope.cn/models/{MODELSCOPE_REPO}/resolve/master/{rel}"
    hfm = f"https://hf-mirror.com/{HF_REPO}/resolve/{MODEL_REV}/{rel}"
    hf = f"https://huggingface.co/{HF_REPO}/resolve/{MODEL_REV}/{rel}"
    if source == "modelscope":
        return [ms, hfm, hf]
    if source == "hf-mirror":
        return [hfm, hf, ms]
    if source == "hf":
        return [hf, hfm, ms]
    return [ms, hfm, hf]


def verify_existing(dst: Path, rel: str, expected_size: int, expected_sha: str) -> str:
    if not dst.exists() or dst.is_symlink():
        raise FileNotFoundError(f"Missing required asset file: {dst}")
    sz = dst.stat().st_size
    if sz != expected_size:
        raise RuntimeError(f"Size mismatch for {rel}: got {sz}, expected {expected_size}")
    got = sha256_file(dst)
    if got != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got}, expected {expected_sha}")
    print(f"[ok]   {rel} ({expected_size} B, sha256={got[:12]}...)", flush=True)
    return got


def download_one(dst: Path, rel: str, expected_size: int, expected_sha: str, source: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not dst.is_symlink() and dst.stat().st_size == expected_size:
        got = sha256_file(dst)
        if got == expected_sha:
            print(f"[ok]   {rel} ({expected_size / (1024**3):.3f} GiB, sha256={got[:12]}...)", flush=True)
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
            if got == expected_sha:
                os.replace(part, dst)
                print(f"[done] {rel} (promoted complete .part, sha256={got[:12]}...)", flush=True)
                return got
            part.unlink(missing_ok=True)
        if part.exists() and part.stat().st_size > expected_size:
            part.unlink(missing_ok=True)
        print(f"[get]  {rel} ({expected_size / (1024**3):.3f} GiB) <- {url}", flush=True)
        cmd = [
            curl_bin, "-fsSL",
            "--retry", "8",
            "--retry-delay", "4",
            "--connect-timeout", "20",
            "--speed-time", "90",
            "--speed-limit", "10240",
            "-C", "-",
            "-o", str(part),
            url,
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and part.exists() and part.stat().st_size == expected_size:
            got = sha256_file(part)
            if got != expected_sha:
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


def fetch_group(
    base_dir: Path,
    specs: list[tuple[str, int, str]],
    source: str,
    workers: int,
    offline: bool,
    prefix: str,
) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    if offline:
        for rel, sz, sha in specs:
            got = verify_existing(base_dir / rel, rel, sz, sha)
            results[f"{prefix}/{rel}"] = {"bytes": sz, "sha256": got}
        return results
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {
            ex.submit(download_one, base_dir / rel, rel, sz, sha, source): (rel, sz)
            for rel, sz, sha in specs
        }
        for fut in as_completed(futs):
            rel, sz = futs[fut]
            got = fut.result()
            results[f"{prefix}/{rel}"] = {"bytes": sz, "sha256": got}
    return results


def load_prompts(prompts_json: Path | None) -> list[str]:
    if prompts_json is None:
        return list(DEFAULT_PROMPTS)
    raw = json.loads(prompts_json.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "prompts" in raw:
        raw = raw["prompts"]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = item.get("h3_recaption") if isinstance(item, dict) else str(item)
        if not text or not isinstance(text, str):
            continue
        text = " ".join(text.strip().split())
        if len(text) < 40 or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= 52:
            break
    if len(out) < 52:
        raise RuntimeError(f"Expected >= 52 unique prompts in {prompts_json}, got {len(out)}")
    return out


def precompute_embeddings(
    out_dir: Path,
    te_dir: Path,
    prompts_json: Path | None,
    device: str,
    max_text_tokens: int,
) -> dict[str, dict[str, object]]:
    import torch
    from safetensors.torch import save_file
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
    from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

    prompts = load_prompts(prompts_json)
    print(f"[precompute] loading Qwen3VLForConditionalGeneration from {te_dir} onto device_map=auto (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(te_dir), subfolder="tokenizer", local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(te_dir), subfolder="processor", local_files_only=True)
    if device == "auto":
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            str(te_dir),
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        )
        run_dev = next(text_encoder.parameters()).device
    else:
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            str(te_dir),
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device)
        run_dev = torch.device(device)
    text_encoder.requires_grad_(False)
    text_encoder.eval()

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_entries: dict[str, dict[str, object]] = {}
    prompts_record: dict[str, list[dict[str, object]]] = {}

    with torch.no_grad():
        for split_name, lo, hi in SPLIT_SPEC:
            tensors: dict[str, torch.Tensor] = {}
            meta_rows: list[dict[str, object]] = []
            for local_i, global_i in enumerate(range(lo, hi)):
                prompt = prompts[global_i]
                token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                if max_text_tokens > 0 and len(token_ids) > max_text_tokens:
                    token_ids = token_ids[:max_text_tokens]
                embeds = get_qwen3vl_prompt_embeds(
                    text_encoder,
                    processor,
                    token_ids,
                    {},
                    text_encoder_layer=TEXT_ENCODER_LAYER,
                    device=run_dev,
                    dtype=torch.bfloat16,
                )
                # Ensure shape [seq_len, 5120] bfloat16 CPU contiguous
                if embeds.ndim == 3 and embeds.shape[0] == 1:
                    embeds_2d = embeds[0]
                elif embeds.ndim == 2:
                    embeds_2d = embeds
                else:
                    raise RuntimeError(f"Unexpected prompt_embeds shape {tuple(embeds.shape)} for sample {global_i}")
                embeds_cpu = embeds_2d.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                tags_cpu = torch.full((embeds_cpu.shape[0],), 1, dtype=torch.int64, device="cpu").contiguous()
                tensors[f"s{local_i:02d}_prompt_embeds"] = embeds_cpu
                tensors[f"s{local_i:02d}_text_token_tags"] = tags_cpu
                meta_rows.append({
                    "split_index": local_i,
                    "global_index": global_i,
                    "num_tokens": int(embeds_cpu.shape[0]),
                    "hidden_size": int(embeds_cpu.shape[1]),
                    "raw_token_ids_len": int(len(token_ids)),
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "prompt": prompt,
                })
                print(f"[embed] {split_name}[{local_i:02d}] global={global_i:02d} shape={tuple(embeds_cpu.shape)}", flush=True)
            st_path = data_dir / f"{split_name}.safetensors"
            tmp_st = data_dir / f".{split_name}.safetensors.tmp"
            save_file(tensors, str(tmp_st), metadata={
                "task": "researchboost/anyflow2_h3_t2va",
                "split": split_name,
                "text_encoder_repo": HF_REPO,
                "text_encoder_rev": MODEL_REV,
                "text_encoder_layer": str(TEXT_ENCODER_LAYER),
            })
            os.replace(tmp_st, st_path)
            os.chmod(st_path, 0o644)
            st_sz = st_path.stat().st_size
            st_sha = sha256_file(st_path)
            out_entries[f"data/{split_name}.safetensors"] = {"bytes": st_sz, "sha256": st_sha}

            meta_obj = {
                "task": "researchboost/anyflow2_h3_t2va",
                "split": split_name,
                "model_repo": HF_REPO,
                "model_rev": MODEL_REV,
                "text_encoder_layer": TEXT_ENCODER_LAYER,
                "num_samples": len(meta_rows),
                "samples": meta_rows,
            }
            mp = data_dir / f"{split_name}_meta.json"
            mp.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            out_entries[f"data/{split_name}_meta.json"] = {"bytes": mp.stat().st_size, "sha256": sha256_file(mp)}
            prompts_record[split_name] = meta_rows
            print(f"[done] data/{split_name}.safetensors ({st_sz / (1024**2):.2f} MiB, sha256={st_sha[:12]}...)", flush=True)

    return out_entries


# Canonical released Qwen3-VL layer-50 embedding split pins (generated on torch==2.8.0+cu128,
# transformers==5.14.1, diffusers==0.42.1 inside the pinned task container image). Must match
# `environment/bootstrap.py:PINNED_ASSET_FILES`.
RELEASED_DATA_FILES: dict[str, tuple[int, str]] = {
    "data/fixture.safetensors": (3065680, "0dfe89cc399ebbc40815f2fe346db72d2892993bd000623c4e3bbcef872917b5"),
    "data/fixture_meta.json": (3791, "0339f9e930c28447737d6d1520007f96260d0d11a9d7d5473cd6692bbd5d1a52"),
    "data/record.safetensors": (6448848, "340644cd0109564c34365ccd569314bde89d108bc81e5c79a41788a8d62070de"),
    "data/record_meta.json": (7349, "b1e8557c94576c08d8b2e218941c4a938ed9deb65239e5d4fa34127208078654"),
    "data/smoke.safetensors": (1640544, "3ce16fb9dfd1c54568494ef28dacfc6f8c64b1a46c9ee4ee17f2d83a6892812a"),
    "data/smoke_meta.json": (2017, "63f1ccd61d91699ddfc4ae5b92701a37f4f2249a4441e1c042c5d6c4ec6075b3"),
    "data/timing.safetensors": (9534824, "da51564bf720e7cedea8085325811d32029ff47c78a247ccee9368de17757071"),
    "data/timing_meta.json": (10912, "5c2f2a8b0542a0f5d38adaaa19d9c5567522f19e7fe44aed42e24fb8d0a10746"),
}


def write_manifest(out_dir: Path, files_map: dict[str, dict[str, object]]) -> Path:
    manifest = {
        "schema": "researchboost.assets.manifest/v1",
        "task": "researchboost/anyflow2_h3_t2va",
        "model_repo": HF_REPO,
        "model_rev": MODEL_REV,
        "model_license": MODEL_LICENSE,
        "text_encoder_layer": TEXT_ENCODER_LAYER,
        "file_count": len(files_map),
        "total_bytes": sum(int(v["bytes"]) for v in files_map.values()),
        "files": dict(sorted(files_map.items())),
    }
    mp = out_dir / "manifest.json"
    tmp = out_dir / ".manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, mp)
    print(
        f"[manifest] {mp}: {manifest['file_count']} files, "
        f"{manifest['total_bytes'] / (1024**3):.3f} GiB, sha256={sha256_file(mp)}",
        flush=True,
    )
    return mp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Runtime asset directory (contains h3/, data/, manifest.json)")
    ap.add_argument(
        "--text-encoder-dir",
        type=Path,
        default=None,
        help="Separate cache dir for retained Qwen3-VL text_encoder/tokenizer/processor (default: <out>_text_encoder)",
    )
    ap.add_argument("--source", choices=("auto", "modelscope", "hf-mirror", "hf"), default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prompts-json", type=Path, default=None, help="Optional JSON file with h3_recaption entries")
    ap.add_argument("--device", default="auto", help="Device for precompute_embeddings ('auto', 'cuda:0', 'cpu')")
    ap.add_argument("--max-text-tokens", type=int, default=256)
    ap.add_argument("--skip-text-encoder", action="store_true", help="Do not download/verify text_encoder cache")
    ap.add_argument(
        "--delete-text-encoder-after-precompute",
        action="store_true",
        help="Remove --text-encoder-dir after precomputing embeddings (default: KEEP on disk)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--models-only", action="store_true", help="Only download/verify transformer + optional text_encoder")
    mode.add_argument("--precompute-only", action="store_true", help="Only precompute data/ embeddings from local text_encoder")
    mode.add_argument("--offline", action="store_true", help="Verify existing runtime bundle offline against manifest/pins")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    te_dir = args.text_encoder_dir.resolve() if args.text_encoder_dir else out_dir.with_name(out_dir.name + "_text_encoder")
    h3_dir = out_dir / "h3"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.offline:
        runtime_files = fetch_group(h3_dir, MODEL_FILES, args.source, 1, True, "h3")
        mp = out_dir / "manifest.json"
        if not mp.exists():
            raise FileNotFoundError(f"Missing manifest.json at {mp}")
        man = json.loads(mp.read_text(encoding="utf-8"))
        for split_name, _, _ in SPLIT_SPEC:
            for suffix in (".safetensors", "_meta.json"):
                rel = f"data/{split_name}{suffix}"
                entry = (man.get("files") or {}).get(rel)
                if not isinstance(entry, dict):
                    raise RuntimeError(f"Missing {rel} in manifest.json")
                pin_sz, pin_sha = RELEASED_DATA_FILES[rel]
                if int(entry["bytes"]) != pin_sz or str(entry["sha256"]) != pin_sha:
                    raise RuntimeError(
                        f"manifest.json pin mismatch for {rel}: "
                        f"got ({entry['bytes']}, {entry['sha256']}) != released ({pin_sz}, {pin_sha})"
                    )
                verify_existing(out_dir / rel, rel, pin_sz, pin_sha)
        print("[offline] ALL 30 runtime assets verified against released pins OK", flush=True)
        return 0

    if args.precompute_only:
        if not args.skip_text_encoder:
            fetch_group(te_dir, TEXT_ENCODER_FILES, args.source, 1, True, "te")
        data_files = precompute_embeddings(out_dir, te_dir, args.prompts_json, args.device, args.max_text_tokens)
        runtime_files = fetch_group(h3_dir, MODEL_FILES, args.source, 1, True, "h3")
        runtime_files.update(data_files)
        write_manifest(out_dir, runtime_files)
        if args.delete_text_encoder_after_precompute and te_dir.exists():
            print(f"[cleanup] removing {te_dir}", flush=True)
            shutil.rmtree(te_dir)
        return 0

    # Download runtime transformer + config files (22 files, 61.729 GiB)
    print(f"=== [1/2] Downloading MiniMax-H3 runtime bundle -> {h3_dir} (22 files, 61.729 GiB) ===", flush=True)
    runtime_files = fetch_group(h3_dir, MODEL_FILES, args.source, args.workers, False, "h3")

    # Download text_encoder cache (34 files, 62.166 GiB) — kept on disk by default
    if not args.skip_text_encoder:
        print(f"=== [2/2] Downloading MiniMax-H3 text_encoder cache -> {te_dir} (34 files, 62.166 GiB) ===", flush=True)
        fetch_group(te_dir, TEXT_ENCODER_FILES, args.source, args.workers, False, "te")

    if args.models_only:
        print("[models-only] ALL pinned model files downloaded and SHA-256 verified OK!", flush=True)
        return 0

    data_files = precompute_embeddings(out_dir, te_dir, args.prompts_json, args.device, args.max_text_tokens)
    runtime_files.update(data_files)
    write_manifest(out_dir, runtime_files)
    if args.delete_text_encoder_after_precompute and te_dir.exists():
        print(f"[cleanup] removing {te_dir}", flush=True)
        shutil.rmtree(te_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
