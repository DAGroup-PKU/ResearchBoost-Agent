"""Regenerate the README result figures (English and Chinese) from cases/*.yaml:

- docs/figures/results-overview{,.zh-CN}.svg: curated featured projects, ranked by speedup
- docs/figures/results-time{,.zh-CN}.svg: baseline vs optimized time for selected projects

All case metadata lives in cases/*.yaml and cases/_domains.yaml. Run:

    python3 scripts/build_results.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

FIGS = Path(__file__).resolve().parent
ROOT = FIGS.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cases_lib import Catalog, load_catalog  # noqa: E402

TEXT = {
    "en": {
        "title": "Featured speedups over each project's own baseline",
        "sub": "{f} of {n} projects · {d} domains",
        "cols": ("#", "Project", "Speedup", "Validation", "Highlight"),
        "valid": {"bitwise": "Bitwise", "stat": "Statistical", "task": "Task metric", "explore": "Exploratory", "manual": "Manual review"},
        "prov": {"upstream": "Upstream", "bench": "Bench", "musa": "MUSA"},
        "sec1": "Upstream Merged &amp; RSI-Infra Bench",
        "sec2": "More Featured Cases",
        "est": "est.",
        "baseline": "1× baseline",
        "community": "Community case",
        "t_title": "Same work, a fraction of the time",
        "t_sub": "Baseline vs optimized, from the project reports",
        "t_base": "baseline",
        "t_opt": "optimized",
        "t_foot": "The R3 and YOCO rows are runs of the released code, so their speedups differ from the headline numbers.",
    },
    "zh": {
        "title": "精选标杆加速比（均相对各项目自身的基线）",
        "sub": "精选 {f} / {n} 个项目 · {d} 个领域",
        "cols": ("#", "项目", "加速比", "验证方式", "亮点"),
        "valid": {"bitwise": "逐位一致", "stat": "统计等价", "task": "任务指标", "explore": "探索性", "manual": "人工复核"},
        "prov": {"upstream": "合入上游", "bench": "Bench", "musa": "MUSA"},
        "sec1": "合入上游 &amp; RSI-Infra Bench",
        "sec2": "更多精选案例",
        "est": "估计",
        "baseline": "1× 基线",
        "community": "社区案例",
        "t_title": "同样的工作，只用几分之一的时间",
        "t_sub": "基线与优化后的耗时，数据来自各项目报告",
        "t_base": "基线",
        "t_opt": "优化后",
        "t_foot": "R3 与 YOCO 两行是公开代码的运行结果，因此加速比与榜单数字不同。",
    },
}

INK, INK2, MUTED = "#241B1C", "#4E4244", "#867678"
ACCENT, GRAY_BAR = "#8C0000", "#D9CFCF"
GRID, STRIPE, SURFACE, BORDER = "#F1EAEA", "#FAF6F6", "#FFFFFF", "#EEE4E4"
FONT = ('-apple-system,BlinkMacSystemFont,"Segoe UI","Helvetica Neue",Helvetica,Arial,'
        '"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif')
W = 1000


def bar_path(x0: float, y: float, x1: float, h: float, rl: float = 2.5, rr: float = 2.5) -> str:
    w = max(0.0, x1 - x0)
    m = min(w / 2, h / 2)
    rl, rr = min(rl, m), min(rr, m)
    return (
        f"M{x0 + rl:.1f} {y:.1f}H{x1 - rr:.1f}"
        + (f"Q{x1:.1f} {y:.1f} {x1:.1f} {y + rr:.1f}V{y + h - rr:.1f}Q{x1:.1f} {y + h:.1f} {x1 - rr:.1f} {y + h:.1f}" if rr > 0 else f"V{y + h:.1f}")
        + f"H{x0 + rl:.1f}"
        + (f"Q{x0:.1f} {y + h:.1f} {x0:.1f} {y + h - rl:.1f}V{y + rl:.1f}Q{x0:.1f} {y:.1f} {x0 + rl:.1f} {y:.1f}" if rl > 0 else f"V{y:.1f}")
        + "Z"
    )


def head(H: int, title: str, desc: str, extra_defs: str = "") -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        f'<desc id="d">{desc}</desc>',
        '<defs>' + extra_defs +
        f'<style>text{{font-family:{FONT}}}'
        f'.title{{font-size:26px;font-weight:700;fill:{INK}}}.sub{{font-size:15px;fill:{MUTED}}}'
        f'.col{{font-size:12.5px;font-weight:600;fill:{MUTED};letter-spacing:.04em}}'
        f'.rank{{font-size:13px;fill:{MUTED};font-variant-numeric:tabular-nums}}'
        f'.name{{font-size:15.5px;font-weight:600;fill:{INK}}}.dom{{font-size:13px;fill:{MUTED}}}'
        f'.val{{font-size:15.5px;font-weight:700;fill:{INK};font-variant-numeric:tabular-nums}}'
        f'.chip{{font-size:12.5px;font-weight:600}}.leg{{font-size:13px;fill:{INK2}}}'
        f'.tick{{font-size:12px;fill:{MUTED};font-variant-numeric:tabular-nums}}.foot{{font-size:12.5px;fill:{MUTED}}}'
        f'.sec{{font-size:12px;font-weight:700;fill:{ACCENT};letter-spacing:.02em}}'
        f'.big{{font-size:26px;font-weight:800;fill:{INK};font-variant-numeric:tabular-nums}}'
        f'.tl{{font-size:13px;fill:{INK2};font-variant-numeric:tabular-nums}}.tlb{{font-size:13px;font-weight:700;fill:{INK};font-variant-numeric:tabular-nums}}'
        f'.q{{font-size:13px;fill:{INK2}}}</style></defs>',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="16" fill="{SURFACE}" stroke="{BORDER}"/>',
    ]


def hatch(pid: str, color: str) -> str:
    return (
        f'<pattern id="{pid}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="6" height="6" fill="{color}" fill-opacity=".28"/><rect width="2.6" height="6" fill="{color}"/></pattern>'
    )


def people(x: float, cy: float, color: str) -> str:
    return (
        f'<g fill="{color}"><g fill-opacity=".5"><circle cx="{x + 9.6:.1f}" cy="{cy - 2.8:.1f}" r="2.1"/>'
        f'<path d="M{x + 6.4:.1f} {cy + 5.5:.1f}Q{x + 6.8:.1f} {cy + 0.6:.1f} {x + 9.6:.1f} {cy + 0.6:.1f}'
        f'Q{x + 12.6:.1f} {cy + 0.6:.1f} {x + 13.2:.1f} {cy + 5.5:.1f}Z"/></g>'
        f'<circle cx="{x + 5:.1f}" cy="{cy - 2.1:.1f}" r="2.5"/>'
        f'<path d="M{x + 0.6:.1f} {cy + 6:.1f}Q{x + 1:.1f} {cy + 1.4:.1f} {x + 5:.1f} {cy + 1.4:.1f}'
        f'Q{x + 9:.1f} {cy + 1.4:.1f} {x + 9.4:.1f} {cy + 6:.1f}Z"/></g>'
    )


def _axis_ticks(max_val: float) -> tuple[float, list[int]]:
    if max_val <= 10.0:
        return 10.0, [0, 2, 4, 6, 8, 10]
    step = 2 if max_val <= 12.0 else (4 if max_val <= 20.0 else 5)
    top = int(math.ceil(max_val / step) * step)
    return float(top), list(range(0, top + 1, step))


def leaderboard(lang: str, cat: Catalog | None = None) -> str:
    cat = cat or load_catalog()
    t = TEXT[lang]
    selected = cat.featured_cases()
    tier1 = [c for c in selected if c.is_upstream_merged or c.is_bench_run]
    tier2 = [c for c in selected if not (c.is_upstream_merged or c.is_bench_run)]
    rows = tier1 + tier2
    total_n = len(cat.cases)
    active_ids = cat.active_domain_ids
    total_d = len(active_ids)
    n = len(rows)

    PAD, TOP, ROW_H, SEC_H, SEC_GAP, BAR_H = 36, 174, 34, 28, 12, 14
    CHIP_W = 96 if lang == "en" else 80
    PROV_W = 84 if lang == "en" else 76
    X_RANK, X_NAME, X0, PLOT_W, X_VAL = PAD + 12, PAD + 42, 286, 344, 730
    X_CHIP = 754
    X_PROV = X_CHIP + CHIP_W + 14

    max_hi = max((c.speedup_hi for c in rows), default=10.0)
    axis_max, ticks = _axis_ticks(max_hi)
    sx = lambda v: X0 + v / axis_max * PLOT_W

    text_width = lambda label: sum(13.5 if ord(ch) > 0x2E80 else 7.1 for ch in label)
    legend, x, legend_y = [], PAD, 106
    for dom_id in active_ids:
        dom = cat.domains[dom_id]
        label = dom.chart_label_en if lang == "en" else dom.chart_label_zh
        width = 18 + text_width(label) + 24
        if x > PAD and x + width > W - PAD:
            x, legend_y = PAD, legend_y + 24
        legend.append((x, legend_y, dom.color, label))
        x += width
    if x + 30 + text_width(t["community"]) > W - PAD:
        x, legend_y = PAD, legend_y + 24
    community_x, community_y = x, legend_y
    TOP += legend_y - 106

    y_sec1 = TOP
    y_t1 = y_sec1 + SEC_H
    y_sec2 = y_t1 + len(tier1) * ROW_H + SEC_GAP
    y_t2 = y_sec2 + SEC_H
    bottom = y_t2 + len(tier2) * ROW_H
    H = bottom + 40

    defs = "".join(hatch(f"h-{dom_id}", cat.domains[dom_id].color) for dom_id in active_ids)
    desc = "; ".join(
        f"{c.short_name} ({cat.domains[c.domain].chart_label_en if lang == 'en' else cat.domains[c.domain].chart_label_zh}) "
        f"{c.speedup_label}{' ' + t['est'] if c.estimate else ''}, {t['valid'][c.validation]}"
        f"{', ' + t['community'] if c.is_community else ''}"
        for c in rows
    )
    o = head(H, t["title"], desc, defs)
    a = o.append
    a(f'<text x="{PAD}" y="56" class="title">{t["title"]}</text>')
    a(f'<text x="{PAD}" y="84" class="sub">{t["sub"].format(f=n, n=total_n, d=total_d)}</text>')

    for lx, ly, color, label in legend:
        a(f'<rect x="{lx:.1f}" y="{ly}" width="12" height="12" rx="3" fill="{color}"/>')
        a(f'<text x="{lx + 18:.1f}" y="{ly + 11}" class="leg">{label}</text>')
    if community_x > PAD:
        a(f'<line x1="{community_x - 6:.1f}" y1="{community_y - 2}" x2="{community_x - 6:.1f}" y2="{community_y + 14}" stroke="{GRAY_BAR}" stroke-width="1"/>')
    a(people(community_x + 10, community_y + 6, MUTED))
    a(f'<text x="{community_x + 30:.1f}" y="{community_y + 11}" class="leg">{t["community"]}</text>')

    cols = t["cols"]
    a(f'<text x="{X_RANK}" y="{TOP - 14}" class="col" text-anchor="middle">{cols[0]}</text>')
    a(f'<text x="{X_NAME}" y="{TOP - 14}" class="col">{cols[1]}</text>')
    a(f'<text x="{X_VAL}" y="{TOP - 14}" class="col" text-anchor="end">{cols[2]}</text>')
    a(f'<text x="{X_CHIP + CHIP_W / 2:.1f}" y="{TOP - 14}" class="col" text-anchor="middle">{cols[3]}</text>')
    a(f'<text x="{X_PROV + PROV_W / 2:.1f}" y="{TOP - 14}" class="col" text-anchor="middle">{cols[4]}</text>')

    def row_y(idx: int) -> int:
        return (y_t1 + idx * ROW_H) if idx < len(tier1) else (y_t2 + (idx - len(tier1)) * ROW_H)

    for sy, stext in ((y_sec1, t["sec1"]), (y_sec2, t["sec2"])):
        a(f'<rect x="{PAD - 8}" y="{sy + 2}" width="{W - 2 * PAD + 16}" height="{SEC_H - 6}" rx="6" fill="#F8F1F1"/>')
        a(f'<text x="{PAD + 4}" y="{sy + 18}" class="sec">{stext}</text>')

    for i in range(n):
        local_i = i if i < len(tier1) else i - len(tier1)
        if local_i % 2 == 0:
            a(f'<rect x="{PAD - 8}" y="{row_y(i)}" width="{W - 2 * PAD + 16}" height="{ROW_H}" rx="6" fill="{STRIPE}"/>')

    for v in ticks:
        a(f'<line x1="{sx(v):.1f}" y1="{y_t1}" x2="{sx(v):.1f}" y2="{y_t1 + len(tier1) * ROW_H}" stroke="{GRID}" stroke-width="1"/>')
        a(f'<line x1="{sx(v):.1f}" y1="{y_t2}" x2="{sx(v):.1f}" y2="{bottom}" stroke="{GRID}" stroke-width="1"/>')
        a(f'<text x="{sx(v):.1f}" y="{bottom + 20}" class="tick" text-anchor="middle">{v}×</text>')
    a(f'<line x1="{sx(1):.1f}" y1="{y_t1 - 2}" x2="{sx(1):.1f}" y2="{y_t1 + len(tier1) * ROW_H}" stroke="{ACCENT}" stroke-width="1" stroke-dasharray="3 3"/>')
    a(f'<line x1="{sx(1):.1f}" y1="{y_t2 - 2}" x2="{sx(1):.1f}" y2="{bottom}" stroke="{ACCENT}" stroke-width="1" stroke-dasharray="3 3"/>')
    a(f'<text x="{sx(1) + 5:.1f}" y="{TOP - 14}" class="tick" fill="{ACCENT}" style="fill:{ACCENT}">{t["baseline"]}</text>')

    chip_style = {
        "bitwise": ("#FBEAEA", "#E7C2C2", ACCENT),
        "stat": ("#F3F0F0", "#E4DCDC", INK2),
        "task": ("#EEF4FA", "#D3E2F0", "#2F5F8A"),
        "explore": ("#FFFFFF", "#D9CFCF", MUTED),
        "manual": ("#F8F1EA", "#E6D5C3", "#7A5634"),
    }
    prov_style = {
        "upstream": ("#E7F8F1", "#A7E3C9", "#0E7A53"),
        "bench": ("#FDF0ED", "#F0C5BC", ACCENT),
        "musa": ("#FFF7E6", "#F0D59B", "#9A6200"),
    }

    for i, c in enumerate(rows):
        cy = row_y(i) + ROW_H / 2
        color = cat.domains[c.domain].color
        a(f'<text x="{X_RANK}" y="{cy + 4.5:.1f}" class="rank" text-anchor="middle">{i + 1}</text>')
        a(f'<circle cx="{X_NAME + 5}" cy="{cy:.1f}" r="5" fill="{color}"/>')
        a(f'<text x="{X_NAME + 18}" y="{cy + 5:.1f}" class="name">{c.short_name}</text>')
        if c.is_community:
            a(people(X0 - 26, cy, MUTED))
        if c.speedup_hi > c.speedup_lo:
            a(f'<path d="{bar_path(X0, cy - BAR_H / 2, sx(c.speedup_hi), BAR_H, 2.5, 2.5)}" fill="{color}" fill-opacity=".35"/>')
            a(f'<path d="{bar_path(X0, cy - BAR_H / 2, sx(c.speedup_lo), BAR_H, 2.5, 0)}" fill="{"url(#h-" + c.domain + ")" if c.estimate else color}"/>')
        else:
            a(f'<path d="{bar_path(X0, cy - BAR_H / 2, sx(c.speedup_lo), BAR_H, 2.5, 2.5)}" fill="{"url(#h-" + c.domain + ")" if c.estimate else color}"/>')
        a(f'<text x="{X_VAL}" y="{cy + 5:.1f}" class="val" text-anchor="end">{c.speedup_label}{"*" if c.estimate else ""}</text>')
        fill, stroke, ink = chip_style[c.validation]
        chip = t["valid"][c.validation]
        dash = ' stroke-dasharray="3 2"' if c.validation == "explore" else ""
        a(f'<rect x="{X_CHIP}" y="{cy - 11:.1f}" width="{CHIP_W}" height="22" rx="11" fill="{fill}" stroke="{stroke}"{dash}/>')
        a(f'<text x="{X_CHIP + CHIP_W / 2:.1f}" y="{cy + 4.5:.1f}" class="chip" text-anchor="middle" style="fill:{ink}">{chip}</text>')
        pkey = "upstream" if c.is_upstream_merged else ("bench" if c.is_bench_run else ("musa" if c.is_musa else None))
        if pkey:
            pf, ps, pi = prov_style[pkey]
            plab = t["prov"][pkey]
            a(f'<rect x="{X_PROV}" y="{cy - 11:.1f}" width="{PROV_W}" height="22" rx="11" fill="{pf}" stroke="{ps}"/>')
            a(f'<text x="{X_PROV + PROV_W / 2:.1f}" y="{cy + 4.5:.1f}" class="chip" text-anchor="middle" style="fill:{pi}">{plab}</text>')
    a('</svg>')
    return "\n".join(o) + "\n"


def time_chart(lang: str, cat: Catalog | None = None) -> str:
    cat = cat or load_catalog()
    t = TEXT[lang]
    showcase = cat.showcase
    PAD, TOP, ROW_H = 36, 128, 84
    X0, FULL = 300, 400
    n = len(showcase)
    H = TOP + n * ROW_H + 52
    defs = hatch("h-est", ACCENT)
    desc = "; ".join(f"{s['name']}: {s['baseline_label']} → {s['optimized_label']} ({s['speedup_label']})" for s in showcase)
    o = head(H, t["t_title"], desc, defs)
    a = o.append
    a(f'<text x="{PAD}" y="56" class="title">{t["t_title"]}</text>')
    a(f'<text x="{PAD}" y="84" class="sub">{t["t_sub"]}</text>')
    kx = W - PAD - 230
    a(f'<rect x="{kx}" y="72" width="22" height="10" rx="3" fill="{GRAY_BAR}"/><text x="{kx + 30}" y="81" class="leg">{t["t_base"]}</text>')
    a(f'<rect x="{kx + 110}" y="72" width="22" height="10" rx="3" fill="{ACCENT}"/><text x="{kx + 140}" y="81" class="leg">{t["t_opt"]}</text>')
    for i, s in enumerate(showcase):
        y = TOP + i * ROW_H
        if i:
            a(f'<line x1="{PAD}" y1="{y - 10}" x2="{W - PAD}" y2="{y - 10}" stroke="{GRID}" stroke-width="1"/>')
        color = cat.domains[s["domain"]].color
        a(f'<circle cx="{PAD + 5}" cy="{y + 14}" r="5" fill="{color}"/>')
        a(f'<text x="{PAD + 18}" y="{y + 19}" class="name">{s["name"]}</text>')
        scope = s["scope_en"] if lang == "en" else s["scope_zh"]
        quality = s["quality_en"] if lang == "en" else s["quality_zh"]
        a(f'<text x="{PAD}" y="{y + 42}" class="dom">{scope}</text>')
        wo = FULL * s["optimized"] / s["baseline"]
        a(f'<path d="{bar_path(X0, y + 4, X0 + FULL, 16)}" fill="{GRAY_BAR}"/>')
        a(f'<text x="{X0 + FULL + 8}" y="{y + 17}" class="tl">{s["baseline_label"]}</text>')
        a(f'<path d="{bar_path(X0, y + 26, X0 + wo, 16)}" fill="{"url(#h-est)" if s["estimate"] else ACCENT}"/>')
        a(f'<text x="{X0 + wo + 8:.1f}" y="{y + 39}" class="tlb">{s["optimized_label"]}</text>')
        a(f'<text x="{X0}" y="{y + 64}" class="q">✓ {quality}</text>')
        a(f'<text x="{W - PAD}" y="{y + 32}" class="big" text-anchor="end">{s["speedup_label"]}</text>')
        if s["estimate"]:
            a(f'<text x="{W - PAD}" y="{y + 50}" class="dom" text-anchor="end">{t["est"]}</text>')
    a(f'<text x="{PAD}" y="{H - 22}" class="foot">{t["t_foot"]}</text>')
    a('</svg>')
    return "\n".join(o) + "\n"


def generate(cat: Catalog | None = None) -> None:
    cat = cat or load_catalog()
    for lang, suffix in (("en", ""), ("zh", ".zh-CN")):
        (FIGS / f"results-overview{suffix}.svg").write_text(leaderboard(lang, cat), encoding="utf-8")
        (FIGS / f"results-time{suffix}.svg").write_text(time_chart(lang, cat), encoding="utf-8")


if __name__ == "__main__":
    generate()
