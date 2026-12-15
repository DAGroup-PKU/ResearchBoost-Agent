"""Compare Mock (torch_mock + emu_cpp) predictions vs Real H200 GPU measurements on Forge v2 workloads."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def compare_pair(tag: str, mock_file: Path, cuda_file: Path):
    if not mock_file.exists() or not cuda_file.exists():
        return []
    m = json.load(open(mock_file))["results"]
    c = json.load(open(cuda_file))["results"]
    rows = []
    print(f"\n=== {tag} ({mock_file.name} vs {cuda_file.name}) ===")
    print(f"{'Strategy':16s} {'Mock ms':>10s} {'GPU ms':>10s} {'Time Err':>9s} | {'Mock GiB':>9s} {'GPU GiB':>9s} {'Mem Err':>8s}")
    print("-" * 78)
    for k in m:
        if k not in c:
            continue
        mt, ct = m[k]["elapsed_ms"], c[k]["elapsed_ms"]
        mm, cm = m[k]["peak_gib"], c[k]["peak_gib"]
        te = (mt / ct - 1.0) if ct else 0.0
        me = (mm / cm - 1.0) if cm else 0.0
        rows.append((tag, k, mt, ct, te, mm, cm, me))
        print(f"{k:16s} {mt:10.2f} {ct:10.2f} {te:+8.1%} | {mm:9.2f} {cm:9.2f} {me:+7.2%}")
    return rows


def main():
    all_rows = []
    for scale in ("1g", "4g", "8g", "16g"):
        for task in ("rollout_eplb", "pd_switch", "mopd_delta"):
            all_rows.extend(compare_pair(
                f"{task} ({scale})",
                RES / f"mock_{scale}_{task}.json",
                RES / f"cuda_{scale}_{task}.json",
            ))
    if all_rows:
        t_errs = [abs(r[4]) for r in all_rows]
        m_errs = [abs(r[7]) for r in all_rows]
        print(f"\nSummary ({len(all_rows)} real-GPU comparisons):")
        print(f"  Time |err|: median={sorted(t_errs)[len(t_errs)//2]:.1%}, mean={sum(t_errs)/len(t_errs):.1%}, max={max(t_errs):.1%}")
        print(f"  HBM  |err|: median={sorted(m_errs)[len(m_errs)//2]:.2%}, mean={sum(m_errs)/len(m_errs):.2%}, max={max(m_errs):.2%}")


if __name__ == "__main__":
    main()
