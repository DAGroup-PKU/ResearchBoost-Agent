#!/usr/bin/env python3
"""Build or verify all ResearchBoost-Agent results artifacts from cases/*.yaml.

Usage:
    python3 scripts/build_results.py                  # regenerate READMEs, docs/results/*, cases.json, SVGs
    python3 scripts/build_results.py --validate-only  # validate cases/*.yaml schema only
    python3 scripts/build_results.py --check          # fail if any generated file is out of date
    python3 scripts/build_results.py --require-trace cases/foo.yaml  # require trace_url on specified new files
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "docs" / "figures"))

from cases_lib import (  # noqa: E402
    CaseRecord,
    Catalog,
    DomainConfig,
    en_count_word,
    load_catalog,
    zh_count_word,
)

BEGIN_TABLES = "<!-- BEGIN:RESULTS_TABLES -->"
END_TABLES = "<!-- END:RESULTS_TABLES -->"


def _render_project_cell(c: CaseRecord, lang: str) -> str:
    cell = f"[{c.readme_name}]({c.repo_url})"
    if c.contributor:
        if lang == "en":
            cell += f" by [@{c.contributor}](https://github.com/{c.contributor})"
        else:
            cell += f"（[@{c.contributor}](https://github.com/{c.contributor}) 贡献）"
    note = c.project_note_en if lang == "en" else c.project_note_zh
    if note:
        if lang == "en":
            cell += f" {note}"
        else:
            cell += note
    elif c.upstream_pr and not c.contributor:
        cell += " (merged upstream)" if lang == "en" else "（已合进上游）"
    return cell


def _render_speedup_cell(c: CaseRecord, lang: str) -> str:
    custom = c.speedup_cell_en if lang == "en" else c.speedup_cell_zh
    if custom:
        return custom
    base = f"**{c.speedup_label}**"
    if c.estimate:
        base += " (est.)" if lang == "en" else "（估算）"
    if c.bench_run_url:
        if lang == "en":
            base += f" ([bench run]({c.bench_run_url}))"
        else:
            base += f"（[bench 成绩]({c.bench_run_url})）"
    return base


def render_readme_tables(cat: Catalog, lang: str) -> str:
    blocks: list[str] = []
    for dom_id in cat.active_domain_ids:
        dom = cat.domains[dom_id]
        cases = cat.cases_by_domain(dom_id)
        dname = dom.name_en if lang == "en" else dom.name_zh
        short_list = ", ".join(c.index_name for c in cases)
        n = len(cases)
        if lang == "en":
            plural = "project" if n == 1 else "projects"
            summary = f"<strong>{dname}</strong> · {n} {plural} — {short_list}"
            header = "| Project | Workload | Speedup |\n|---|---|---:|"
            link_label = dom.report_link_en
        else:
            summary = f"<strong>{dname}</strong> · {n} 个项目 — {short_list}"
            header = "| 项目 | 工作负载 | 加速比 |\n|---|---|---:|"
            link_label = dom.report_link_zh

        rows = []
        for c in cases:
            pcell = _render_project_cell(c, lang)
            wcell = c.workload_en if lang == "en" else c.workload_zh
            scell = _render_speedup_cell(c, lang)
            rows.append(f"| {pcell} | {wcell} | {scell} |")

        block = (
            "<details>\n"
            f"<summary>{summary}</summary>\n\n"
            f"{header}\n"
            + "\n".join(rows)
            + f"\n\n[{link_label}](docs/results/{dom.report_file})\n\n"
            "</details>"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def render_readme(cat: Catalog, lang: str, current_text: str) -> str:
    text = current_text
    n = len(cat.cases)
    d = len(cat.active_domain_ids)
    top = cat.max_speedup_case()
    featured = cat.featured_cases()
    f_count = len(featured)
    f_top = featured[0]
    f_bot = featured[-1]

    if lang == "en":
        d_word = en_count_word(d)
        card_alt = (
            f"Up to {top.speedup_label} faster across {d_word} research domains: "
            f"{n} projects, each measured against its own baseline."
        )
        text = re.sub(
            r'(<img src="docs/assets/readme/card-results-en\.png" alt=")[^"]*(")',
            rf'\g<1>{card_alt}\2',
            text,
            count=1,
        )
        ov_alt = (
            f"Featured {f_count} of {n} projects ranked by speedup over their own baselines, "
            f"from {f_top.speedup_label} ({f_top.short_name}) to {f_bot.speedup_label} ({f_bot.short_name}), "
            f"prioritizing Upstream Merged and RSI-Infra Bench flagships"
        )
        text = re.sub(
            r'(<img src="docs/figures/results-overview\.svg" alt=")[^"]*(")',
            rf'\g<1>{ov_alt}\2',
            text,
            count=1,
        )
        text = re.sub(
            r"(Browse all \*\*)\d+( projects\*\*)",
            rf"\g<1>{n}\2",
            text,
            count=1,
        )
        text = re.sub(
            r"(\|\s*\[`docs/results/`\]\(docs/results\)\s*\|\s*Results from )\d+( projects)",
            rf"\g<1>{n}\2",
            text,
            count=1,
        )
        text = re.sub(
            r"(\|\s*\[`cases/`\]\(cases\)\s*\|\s*Single source of truth for all )\d+( cases)",
            rf"\g<1>{n}\2",
            text,
            count=1,
        )
    else:
        d_word = zh_count_word(d)
        card_alt = f"最高 {top.speedup_label} 加速，覆盖{d_word}个研究领域：{n} 个项目，每个都与自身的基线对比。"
        text = re.sub(
            r'(<img src="docs/assets/readme/card-results-zh\.png" alt=")[^"]*(")',
            rf'\g<1>{card_alt}\2',
            text,
            count=1,
        )
        ov_alt = (
            f"精选 {f_count} / {n} 个项目按相对自身基线的加速比排名，"
            f"从 {f_top.speedup_label}（{f_top.short_name}）到 {f_bot.speedup_label}（{f_bot.short_name}），"
            f"优先展示合入上游与 RSI-Infra Bench 标杆案例"
        )
        text = re.sub(
            r'(<img src="docs/figures/results-overview\.zh-CN\.svg" alt=")[^"]*(")',
            rf'\g<1>{ov_alt}\2',
            text,
            count=1,
        )
        text = re.sub(
            r"(浏览全部 \*\*)\d+( 个项目\*\*)",
            rf"\g<1>{n}\2",
            text,
            count=1,
        )
        text = re.sub(
            r"(\|\s*\[`docs/results/`\]\(docs/results\)\s*\|\s*)\d+( 个项目的分类报告)",
            rf"\g<1>{n}\2",
            text,
            count=1,
        )
        text = re.sub(
            r"(\|\s*\[`cases/`\]\(cases\)\s*\|\s*全部 )\d+( 个案例的单一数据源)",
            rf"\g<1>{n}\2",
            text,
            count=1,
        )

    tables_md = f"{BEGIN_TABLES}\n{render_readme_tables(cat, lang)}\n{END_TABLES}"
    if BEGIN_TABLES in text and END_TABLES in text:
        text = re.sub(
            rf"{re.escape(BEGIN_TABLES)}.*?{re.escape(END_TABLES)}",
            tables_md,
            text,
            count=1,
            flags=re.S,
        )
    else:
        # First-time insertion: replace from first domain <details> inside Results through last </details> before index link
        pattern = r"(<details>\s*<summary><strong>.*?</details>)(?=\s*\n\s*\[(?:Full results index|完整结果索引))"
        new_text, count = re.subn(pattern, tables_md, text, count=1, flags=re.S)
        if count != 1:
            raise RuntimeError(f"Could not locate results <details> block in README ({lang})")
        text = new_text
    return text


def render_results_index(cat: Catalog) -> str:
    n = len(cat.cases)
    d = len(cat.active_domain_ids)
    lines = [
        "# Research results",
        "",
        "[← ResearchBoost-Agent](../../README.md#results)",
        "",
        f"**{n} projects · {d} research domains**",
        "",
        "Each report includes the workload, hardware, timing and validation results, with links to the project’s code and experiments.",
        "",
        "| Domain | Projects | Report |",
        "|---|---|---|",
    ]
    for dom_id in cat.active_domain_ids:
        dom = cat.domains[dom_id]
        cases = cat.cases_by_domain(dom_id)
        entries = []
        for c in cases:
            if c.index_linked:
                item = f"[{c.index_name}]({c.repo_url})"
            else:
                item = c.index_name
            if c.contributor:
                item += f" by [@{c.contributor}](https://github.com/{c.contributor})"
            entries.append(item)
        lines.append(f"| {dom.name_en} | {', '.join(entries)} | [Open report]({dom.report_file}) |")
    lines.append("")
    if cat.results_index_notes:
        lines.append(cat.results_index_notes)
    return "\n".join(lines).rstrip() + "\n"


def _synthesize_case_report(c: CaseRecord) -> str:
    parts: list[str] = []
    header_bits = [f"**{c.workload_en}**"]
    if c.contributor:
        header_bits.append(f"by [@{c.contributor}](https://github.com/{c.contributor})")
    if c.upstream_pr:
        header_bits.append(f"merged upstream in [PR]({c.upstream_pr})")
    parts.append(" · ".join(header_bits))
    parts.append("")
    parts.append("| Item | Result |")
    parts.append("|---|---|")
    parts.append(f"| Speedup | {_render_speedup_cell(c, 'en')} |")
    if c.hardware:
        parts.append(f"| Hardware | {c.hardware} |")
    if c.measurement_scope:
        parts.append(f"| Measurement scope | {c.measurement_scope} |")
    val_text = c.validation_summary or f"Tier {c.tier} ({c.validation})"
    parts.append(f"| Validation | {val_text} |")
    if c.summary:
        parts.append("")
        parts.append(c.summary.strip())

    links: list[tuple[str, str]] = [("Code & project README ↗", c.repo_url)]
    if c.upstream_pr:
        links.append(("Upstream PR ↗", c.upstream_pr))
    if c.trace_url:
        links.append(("Work log ↗", c.trace_url))
    if c.agent_trace_url:
        links.append(("Optimization trace ↗", c.agent_trace_url))
    for lbl, url in c.extra_links:
        links.append((lbl, url))
    if c.issue:
        links.append((f"RBA case #{c.issue}", f"https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/{c.issue}"))
    parts.append("")
    parts.append(" · ".join(f"[{lbl}]({url})" for lbl, url in links))
    return "\n".join(parts)


def render_domain_report(dom: DomainConfig, cases: list[CaseRecord]) -> str:
    n = len(cases)
    plural = "project" if n == 1 else "projects"
    # Match link labels used in existing domain headers
    toc_sep = ", " if dom.id == "vid" else " · "
    toc_items = []
    for c in cases:
        label = c.project if dom.id == "3d" and c.slug == "faster-vggt" else c.index_name
        toc_items.append(f"[{label}](#{c.anchor})")

    lines = [
        f"# {dom.name_en}",
        "",
        "[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)",
        "",
        f"{n} {plural} · {toc_sep.join(toc_items)}",
    ]
    if dom.report_intro:
        lines.extend(["", dom.report_intro])

    extra_by_after: dict[str, list[dict[str, str]]] = {}
    for ex in dom.extra_sections:
        extra_by_after.setdefault(ex.get("after", ""), []).append(ex)

    for c in cases:
        lines.append("")
        lines.append(f"## {c.project}")
        lines.append("")
        body = c.report_markdown.strip() if c.report_markdown else _synthesize_case_report(c)
        lines.append(body)
        for ex in extra_by_after.get(c.slug, []):
            lines.append("")
            lines.append(f"## {ex['heading']}")
            lines.append("")
            lines.append(ex["body"].strip())

    return "\n".join(lines).rstrip() + "\n"


def render_cases_json(cat: Catalog) -> str:
    active_domains = []
    for dom_id in cat.active_domain_ids:
        dom = cat.domains[dom_id]
        dom_cases = cat.cases_by_domain(dom_id)
        active_domains.append({
            "id": dom.id,
            "name_en": dom.name_en,
            "name_zh": dom.name_zh,
            "color": dom.color,
            "report_file": dom.report_file,
            "count": len(dom_cases),
        })

    cases_payload = []
    for c in cat.cases_ranked():
        dom = cat.domains[c.domain]
        cases_payload.append({
            "slug": c.slug,
            "project": c.project,
            "short_name": c.short_name,
            "domain": c.domain,
            "domain_en": dom.name_en,
            "domain_zh": dom.name_zh,
            "speedup": [c.speedup_lo, c.speedup_hi] if c.speedup_hi > c.speedup_lo else c.speedup_lo,
            "speedup_lo": c.speedup_lo,
            "speedup_hi": c.speedup_hi,
            "speedup_label": c.speedup_label,
            "tier": c.tier,
            "validation": c.validation,
            "estimate": c.estimate,
            "chip": c.chip,
            "repo_url": c.repo_url,
            "contributor": c.contributor,
            "is_community": c.is_community,
            "upstream_pr": c.upstream_pr,
            "is_upstream_merged": c.is_upstream_merged,
            "bench_run_url": c.bench_run_url,
            "is_bench_run": c.is_bench_run,
            "featured": c.featured,
            "hardware": c.hardware,
            "workload_en": c.workload_en,
            "workload_zh": c.workload_zh,
            "trace_url": c.trace_url,
            "agent_trace_url": c.agent_trace_url,
            "issue": c.issue,
            "report_url": f"docs/results/{dom.report_file}#{c.anchor}",
        })

    payload = {
        "schema": "rba-cases@1",
        "source": "cases/*.yaml",
        "total_projects": len(cat.cases),
        "total_domains": len(active_domains),
        "max_speedup": cat.max_speedup_case().speedup_hi,
        "max_speedup_label": cat.max_speedup_case().speedup_label,
        "domains": active_domains,
        "cases": cases_payload,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def generate_all_outputs(cat: Catalog) -> dict[Path, str]:
    import make_results_overview as mro

    outputs: dict[Path, str] = {}
    en_readme = ROOT / "README.md"
    zh_readme = ROOT / "README.zh-CN.md"
    outputs[en_readme] = render_readme(cat, "en", en_readme.read_text(encoding="utf-8"))
    outputs[zh_readme] = render_readme(cat, "zh", zh_readme.read_text(encoding="utf-8"))
    outputs[ROOT / "docs/results/README.md"] = render_results_index(cat)
    for dom_id in cat.active_domain_ids:
        dom = cat.domains[dom_id]
        outputs[ROOT / "docs/results" / dom.report_file] = render_domain_report(dom, cat.cases_by_domain(dom_id))
    outputs[ROOT / "docs/results/cases.json"] = render_cases_json(cat)

    for lang, suffix in (("en", ""), ("zh", ".zh-CN")):
        outputs[ROOT / f"docs/figures/results-overview{suffix}.svg"] = mro.leaderboard(lang, cat)
        outputs[ROOT / f"docs/figures/results-time{suffix}.svg"] = mro.time_chart(lang, cat)
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser(description="Build or verify results from cases/*.yaml")
    ap.add_argument("--validate-only", action="store_true", help="Only validate cases/*.yaml schema")
    ap.add_argument("--check", action="store_true", help="Verify committed outputs match cases/*.yaml")
    ap.add_argument(
        "--require-trace",
        nargs="*",
        default=[],
        help="Require trace_url (WORK_LOG.md) on the listed newly added community case YAML files",
    )
    args = ap.parse_args()

    cat = load_catalog()

    # Enforce trace_url + full agent_trace_url requirement on newly submitted community YAML files
    req_set = {Path(p).resolve() for p in args.require_trace}
    if req_set:
        for c in cat.cases:
            if c.path.resolve() in req_set and c.is_community:
                rel = c.path.relative_to(ROOT).as_posix()
                if not c.trace_url:
                    cat.errors.append(
                        f"{rel}: new community case must provide 'trace_url' "
                        "(link to full WORK_LOG.md, including failed rounds)"
                    )
                if not c.agent_trace_url:
                    cat.errors.append(
                        f"{rel}: new community case must provide 'agent_trace_url' "
                        "(link to rba-trace/ bundle or sessions/*.sanitized.jsonl.gz exported via goal/export_case_trace.sh)"
                    )
                elif c.agent_trace_url.rstrip("/").lower().endswith("/trace.md"):
                    cat.errors.append(
                        f"{rel}: 'agent_trace_url' points only to TRACE.md summary; "
                        "link the full rba-trace/ directory (containing sessions/*.sanitized.jsonl.gz) "
                        "or the sanitized session .jsonl.gz file directly"
                    )

    for w in cat.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if cat.errors:
        for e in cat.errors:
            print(f"error: {e}", file=sys.stderr)
        print(f"\n{len(cat.errors)} case validation error(s) found.", file=sys.stderr)
        return 1

    print(f"Validated {len(cat.cases)} cases across {len(cat.active_domain_ids)} active domains.")
    if args.validate_only:
        return 0

    outputs = generate_all_outputs(cat)
    if args.check:
        mismatches = []
        for path, expected in outputs.items():
            rel = path.relative_to(ROOT).as_posix()
            if not path.exists():
                mismatches.append(f"{rel}: missing generated file")
                continue
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                mismatches.append(f"{rel}: out of sync with cases/*.yaml")
                diff = list(
                    difflib.unified_diff(
                        actual.splitlines(),
                        expected.splitlines(),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                        n=2,
                        lineterm="",
                    )
                )
                for line in diff[:30]:
                    print(line, file=sys.stderr)
                if len(diff) > 30:
                    print(f"... ({len(diff) - 30} more diff lines)", file=sys.stderr)
        if mismatches:
            print("\nOut-of-sync generated files:", file=sys.stderr)
            for m in mismatches:
                print(f"  - {m}", file=sys.stderr)
            print("Run `python3 scripts/build_results.py` to regenerate.", file=sys.stderr)
            return 1
        print(f"All {len(outputs)} generated files match cases/*.yaml.")
        return 0

    changed = []
    for path, content in outputs.items():
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            changed.append(path.relative_to(ROOT).as_posix())

    if changed:
        print("Updated:")
        for rel in changed:
            print(f"  - {rel}")
    else:
        print("All generated files are already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
