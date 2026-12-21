"""Single-source-of-truth loader and validator for ResearchBoost-Agent cases/*.yaml."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = ROOT / "cases"
DOMAINS_FILE = CASES_DIR / "_domains.yaml"

VALID_TIERS = {"N0", "N1", "N2", "task", "explore", "manual", "upstream-merged"}
VALID_VALIDATIONS = {"bitwise", "stat", "task", "explore", "manual"}
TIER_TO_VALIDATION = {
    "N0": "bitwise",
    "N1": "stat",
    "N2": "stat",
    "task": "task",
    "explore": "explore",
    "manual": "manual",
    "upstream-merged": "stat",
}
SPEEDUP_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?×")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")

EN_NUM_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve",
}
ZH_NUM_WORDS = {
    1: "一", 2: "两", 3: "三", 4: "四", 5: "五",
    6: "六", 7: "七", 8: "八", 9: "九", 10: "十",
    11: "十一", 12: "十二",
}


def en_count_word(n: int) -> str:
    return EN_NUM_WORDS.get(n, str(n))


def zh_count_word(n: int) -> str:
    return ZH_NUM_WORDS.get(n, str(n))


def _places(number: Any) -> int:
    s = number if isinstance(number, str) else repr(number)
    return len(s.split(".")[1]) if "." in s else 0


def _rounded(number: Any, digits: int) -> Decimal:
    return Decimal(str(number)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def format_speedup_label(lo: float, hi: float) -> str:
    if hi > lo:
        return f"{lo:.2f}–{hi:.2f}×"
    return f"{lo:.2f}×"


@dataclass
class DomainConfig:
    id: str
    name_en: str
    name_zh: str
    chart_label_en: str
    chart_label_zh: str
    card_label_en: str
    card_label_zh: str
    color: str
    report_file: str
    report_link_en: str = "Measurement setup & validation →"
    report_link_zh: str = "实验设置与验证记录（英文） →"
    card_featured_slug: str | None = None
    report_intro: str = ""
    extra_sections: list[dict[str, str]] = field(default_factory=list)


@dataclass
class CaseRecord:
    path: Path
    slug: str
    project: str
    short_name: str
    readme_name: str
    index_name: str
    domain: str
    speedup_lo: float
    speedup_hi: float
    speedup_raw: float | tuple[float, float]
    speedup_label: str
    tier: str
    validation: str
    estimate: bool
    chip: str
    repo_url: str
    contributor: str | None
    upstream_pr: str | None
    bench_run_url: str | None
    featured: bool
    order: int
    hardware: str
    workload_en: str
    workload_zh: str
    trace_url: str | None
    agent_trace_url: str | None
    issue: int | None
    project_note_en: str | None
    project_note_zh: str | None
    speedup_cell_en: str | None
    speedup_cell_zh: str | None
    index_linked: bool
    report_markdown: str | None
    measurement_scope: str | None
    validation_summary: str | None
    summary: str | None
    extra_links: list[tuple[str, str]]

    @property
    def is_community(self) -> bool:
        return bool(self.contributor)

    @property
    def is_upstream_merged(self) -> bool:
        return bool(self.upstream_pr) or self.tier == "upstream-merged"

    @property
    def is_bench_run(self) -> bool:
        return bool(self.bench_run_url)

    @property
    def is_musa(self) -> bool:
        return self.chip.upper() == "MUSA"

    @property
    def anchor(self) -> str:
        return re.sub(r"[^\w\- ]", "", self.project.strip().lower()).replace(" ", "-")


@dataclass
class Catalog:
    domains: dict[str, DomainConfig]
    domain_order: list[str]
    cases: list[CaseRecord]
    showcase: list[dict[str, Any]]
    results_index_notes: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def active_domain_ids(self) -> list[str]:
        present = {c.domain for c in self.cases}
        return [d for d in self.domain_order if d in present]

    def cases_by_domain(self, domain_id: str) -> list[CaseRecord]:
        items = [c for c in self.cases if c.domain == domain_id]
        items.sort(key=lambda c: (c.order, -c.speedup_hi, c.slug))
        return items

    def cases_ranked(self) -> list[CaseRecord]:
        return sorted(self.cases, key=lambda c: (-c.speedup_hi, -c.speedup_lo, c.slug))

    def featured_cases(self) -> list[CaseRecord]:
        ranked = self.cases_ranked()
        featured = [c for c in ranked if c.featured]
        return featured if featured else ranked[:14]

    def max_speedup_case(self) -> CaseRecord:
        return self.cases_ranked()[0]

    def card_domains(self) -> list[tuple[DomainConfig, CaseRecord]]:
        by_slug = {c.slug: c for c in self.cases}
        rows: list[tuple[DomainConfig, CaseRecord]] = []
        for dom_id in self.active_domain_ids:
            dom = self.domains[dom_id]
            dom_cases = self.cases_by_domain(dom_id)
            if dom.card_featured_slug and dom.card_featured_slug in by_slug:
                rep = by_slug[dom.card_featured_slug]
            else:
                rep = max(dom_cases, key=lambda c: (c.speedup_hi, c.speedup_lo))
            rows.append((dom, rep))
        rows.sort(key=lambda pair: (-pair[1].speedup_hi, self.domain_order.index(pair[0].id)))
        return rows


def load_catalog(cases_dir: Path = CASES_DIR) -> Catalog:
    errors: list[str] = []
    warnings: list[str] = []
    domains_path = cases_dir / "_domains.yaml"
    if not domains_path.exists():
        raise FileNotFoundError(f"Missing {domains_path}")

    raw_cfg = yaml.safe_load(domains_path.read_text(encoding="utf-8")) or {}
    domains: dict[str, DomainConfig] = {}
    domain_order: list[str] = []
    alias_to_id: dict[str, str] = {}

    for d in raw_cfg.get("domains", []):
        dc = DomainConfig(
            id=d["id"],
            name_en=d["name_en"],
            name_zh=d["name_zh"],
            chart_label_en=d.get("chart_label_en", d["name_en"]),
            chart_label_zh=d.get("chart_label_zh", d["name_zh"]),
            card_label_en=d.get("card_label_en", d["name_en"]),
            card_label_zh=d.get("card_label_zh", d["name_zh"]),
            color=d["color"],
            report_file=d["report_file"],
            report_link_en=d.get("report_link_en", "Measurement setup & validation →"),
            report_link_zh=d.get("report_link_zh", "实验设置与验证记录（英文） →"),
            card_featured_slug=d.get("card_featured_slug"),
            report_intro=(d.get("report_intro") or "").strip(),
            extra_sections=d.get("extra_sections") or [],
        )
        domains[dc.id] = dc
        domain_order.append(dc.id)
        for alias in (dc.id, dc.name_en, dc.chart_label_en, dc.card_label_en, dc.name_zh):
            alias_to_id[alias.strip().casefold()] = dc.id

    case_files = sorted(
        p for p in cases_dir.glob("*.yaml") if not p.name.startswith("_")
    )
    cases: list[CaseRecord] = []
    seen_slugs: set[str] = set()
    seen_short: set[str] = set()

    for path in case_files:
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: YAML parse error: {exc}")
            continue
        if not isinstance(data, dict):
            errors.append(f"{rel}: root YAML value must be a mapping")
            continue

        slug = str(data.get("slug") or path.stem).strip()
        if slug != path.stem:
            errors.append(f"{rel}: slug {slug!r} must match filename stem {path.stem!r}")
        if not SLUG_RE.match(slug):
            errors.append(f"{rel}: slug {slug!r} must be lowercase kebab-case (a-z, 0-9, -)")
        if slug in seen_slugs:
            errors.append(f"{rel}: duplicate slug {slug!r}")
        seen_slugs.add(slug)

        project = str(data.get("project") or "").strip()
        if not project:
            errors.append(f"{rel}: missing required field 'project'")
            continue

        short_name = str(data.get("short_name") or re.sub(r"^Faster[-_ ]+", "", project)).strip()
        if short_name in seen_short:
            errors.append(f"{rel}: duplicate short_name {short_name!r}")
        seen_short.add(short_name)

        raw_dom = str(data.get("domain") or "").strip()
        dom_id = alias_to_id.get(raw_dom.casefold())
        if not dom_id:
            errors.append(
                f"{rel}: unknown domain {raw_dom!r}; expected one of {', '.join(domain_order)}"
            )
            continue

        sp = data.get("speedup")
        is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
        if is_num(sp):
            sp_lo = sp_hi = float(sp)
            sp_raw: float | tuple[float, float] = sp
        elif isinstance(sp, list) and len(sp) == 2 and all(is_num(x) for x in sp) and sp[0] <= sp[1]:
            sp_lo, sp_hi = float(sp[0]), float(sp[1])
            sp_raw = (sp[0], sp[1])
        else:
            errors.append(f"{rel}: 'speedup' must be a positive number or [low, high] pair")
            continue

        sp_label = str(data.get("speedup_label") or format_speedup_label(sp_lo, sp_hi)).strip()
        stated = [n for pair in SPEEDUP_RE.findall(sp_label) for n in pair if n]
        expected_n = 1 if sp_hi == sp_lo else 2
        if len(stated) != expected_n or not all(
            _rounded(v, _places(s)) == Decimal(s) for v, s in zip((sp_lo, sp_hi), stated)
        ):
            errors.append(f"{rel}: speedup_label {sp_label!r} does not round from speedup {sp!r}")
        elif any(_places(s) > 2 for s in stated):
            errors.append(
                f"{rel}: speedup_label {sp_label!r} must use at most 2 decimal places "
                f"(e.g. {format_speedup_label(sp_lo, sp_hi)!r}, or omit speedup_label to auto-format)"
            )

        tier = str(data.get("tier") or "").strip()
        if tier not in VALID_TIERS:
            errors.append(f"{rel}: 'tier' must be one of {sorted(VALID_TIERS)}, got {tier!r}")
            continue

        validation = str(data.get("validation") or TIER_TO_VALIDATION[tier]).strip()
        if validation not in VALID_VALIDATIONS:
            errors.append(f"{rel}: 'validation' must be one of {sorted(VALID_VALIDATIONS)}, got {validation!r}")
            continue

        estimate = bool(data.get("estimate", False))
        chip = str(data.get("chip") or "NVIDIA").strip()

        repo_url = str(data.get("repo_url") or "").strip()
        if not repo_url.startswith(("http://", "https://")):
            errors.append(f"{rel}: 'repo_url' must be an http(s) URL, got {repo_url!r}")

        workload_en = str(data.get("workload_en") or "").strip()
        if not workload_en:
            errors.append(f"{rel}: missing required field 'workload_en'")
        workload_zh = str(data.get("workload_zh") or "").strip() or workload_en

        contributor = data.get("contributor")
        if contributor is not None:
            contributor = str(contributor).strip().lstrip("@") or None

        upstream_pr = data.get("upstream_pr")
        if upstream_pr is not None:
            upstream_pr = str(upstream_pr).strip() or None
            if upstream_pr and not upstream_pr.startswith(("http://", "https://")):
                errors.append(f"{rel}: 'upstream_pr' must be null or an http(s) URL")

        bench_run_url = data.get("bench_run_url")
        if bench_run_url is not None:
            bench_run_url = str(bench_run_url).strip() or None

        trace_url = data.get("trace_url")
        if trace_url is not None:
            trace_url = str(trace_url).strip() or None
            if trace_url and not trace_url.startswith(("http://", "https://")):
                errors.append(f"{rel}: 'trace_url' must be null or an http(s) URL")

        agent_trace_url = data.get("agent_trace_url")
        if agent_trace_url is not None:
            agent_trace_url = str(agent_trace_url).strip() or None
            if agent_trace_url and not agent_trace_url.startswith(("http://", "https://")):
                errors.append(f"{rel}: 'agent_trace_url' must be null or an http(s) URL")

        raw_extra = data.get("extra_links") or []
        extra_links: list[tuple[str, str]] = []
        for item in raw_extra:
            if isinstance(item, list) and len(item) == 2:
                extra_links.append((str(item[0]), str(item[1])))

        cases.append(
            CaseRecord(
                path=path,
                slug=slug,
                project=project,
                short_name=short_name,
                readme_name=str(data.get("readme_name") or project).strip(),
                index_name=str(data.get("index_name") or short_name).strip(),
                domain=dom_id,
                speedup_lo=sp_lo,
                speedup_hi=sp_hi,
                speedup_raw=sp_raw,
                speedup_label=sp_label,
                tier=tier,
                validation=validation,
                estimate=estimate,
                chip=chip,
                repo_url=repo_url,
                contributor=contributor,
                upstream_pr=upstream_pr,
                bench_run_url=bench_run_url,
                featured=bool(data["featured"]) if "featured" in data else bool(upstream_pr),
                order=int(data.get("order", 1000)),
                hardware=str(data.get("hardware") or "").strip(),
                workload_en=workload_en,
                workload_zh=workload_zh,
                trace_url=trace_url,
                agent_trace_url=agent_trace_url,
                issue=int(data["issue"]) if data.get("issue") is not None else None,
                project_note_en=data.get("project_note_en"),
                project_note_zh=data.get("project_note_zh"),
                speedup_cell_en=data.get("speedup_cell_en"),
                speedup_cell_zh=data.get("speedup_cell_zh"),
                index_linked=bool(data.get("index_linked", True)),
                report_markdown=data.get("report_markdown"),
                measurement_scope=data.get("measurement_scope"),
                validation_summary=data.get("validation_summary"),
                summary=data.get("summary"),
                extra_links=extra_links,
            )
        )

    return Catalog(
        domains=domains,
        domain_order=domain_order,
        cases=cases,
        showcase=raw_cfg.get("showcase", []),
        results_index_notes=(raw_cfg.get("results_index_notes") or "").strip(),
        errors=errors,
        warnings=warnings,
    )
