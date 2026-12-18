#!/usr/bin/env python3
"""Deterministically build the frozen MiniMax-H3 T2VA prompt parquets.

Uses the exact T2VA schema and first 4 prompts from upstream
`verl-omni/tests/special_e2e/create_dummy_h3_data.py` (commit dc8c7faf):
  - train.parquet: 32 rows (4 unique T2VA prompts repeated 8x, preserving index 0..3)
  - test.parquet:   2 rows (first 2 prompts, index 0..1)
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

SYSTEM_PROMPT = (
    "Generate a short audio-video clip matching the following description. "
    "Focus on visible motion and matching ambient sound."
)

PROMPTS = [
    "A wooden wind chime swaying gently in the breeze on a sunny porch.",
    "Rain hitting a metal roof at night, faint distant thunder.",
    "A cat purring while curled up next to a crackling fireplace.",
    "Waves lapping against a sandy shore under a pastel sunset.",
]


def _make_row(split: str, index: int, prompt_text: str) -> dict:
    return {
        "data_source": "minimax_h3/dummy_t2av",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ],
        "negative_prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": " "},
        ],
        "ability": "t2av",
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {"split": split, "index": int(index)},
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", required=True, help="Directory to write train.parquet and test.parquet")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_train = [_make_row("train", i, PROMPTS[i]) for i in range(4)]
    train_df = pd.concat([pd.DataFrame(base_train)] * 8, ignore_index=True)
    test_df = pd.DataFrame([_make_row("test", i, PROMPTS[i]) for i in range(2)])

    train_path = out_dir / "train.parquet"
    test_path = out_dir / "test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path)

    print(f"wrote {len(train_df)} rows -> {train_path} (sha256={sha256_file(train_path)})")
    print(f"wrote {len(test_df)} rows -> {test_path} (sha256={sha256_file(test_path)})")


if __name__ == "__main__":
    main()
