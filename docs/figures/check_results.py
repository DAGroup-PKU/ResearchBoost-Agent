"""Check that every listing of the results agrees with PROJECTS.

An accepted case is listed in five places: README.md and README.zh-CN.md (a row in the domain's table, and the
counts), docs/results/<domain>.md (a section), docs/results/README.md (the domain row, and the counts) and
PROJECTS in docs/figures/make_results_overview.py. The image alt texts in both READMEs and the results card in
docs/assets/readme/render.py quote the totals too. This script compares all of them with PROJECTS: project and
domain counts, the projects of each domain, speedups, and the estimate and community marks. It prints every
disagreement with its file and line and exits with status 1 if there is any. It reads the two Python files
without running them, and needs only the standard library:

    python3 docs/figures/check_results.py
"""
import ast
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs/figures/make_results_overview.py"
RENDER = ROOT / "docs/assets/readme/render.py"
READMES = {"en": ROOT / "README.md", "zh": ROOT / "README.zh-CN.md"}
RESULTS = ROOT / "docs/results"
INDEX = RESULTS / "README.md"

errors, notes = [], []


def error(path, line, message):
    errors.append((path.relative_to(ROOT).as_posix(), line or 1, message))


def note(path, line, message):
    notes.append((path.relative_to(ROOT).as_posix(), line or 1, message))


# ---------------------------------------------------------------- numbers and names

NUM = r"\d+(?:\.\d+)?"
SPEEDUP = re.compile(rf"(?<![\d.])({NUM})(?:\s*[–-]\s*({NUM}))?×")
EN_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
            "sixteen seventeen eighteen nineteen twenty").split()
ZH_DIGITS = "零一二三四五六七八九"
COUNT_WORD = r"\d+|[A-Za-z]+|[零一二两三四五六七八九十]+"


def to_int(word):
    """28, 'seven' or '七' as an int; None for anything else."""
    if word.isdigit():
        return int(word)
    if word.lower() in EN_WORDS:
        return EN_WORDS.index(word.lower())
    w = word.replace("两", "二")
    if w and all(c in ZH_DIGITS + "十" for c in w) and w.count("十") <= 1:
        if "十" not in w:
            return ZH_DIGITS.index(w) if len(w) == 1 else None
        tens, _, ones = w.partition("十")
        if len(tens) > 1 or len(ones) > 1:
            return None
        return (ZH_DIGITS.index(tens) if tens else 1) * 10 + (ZH_DIGITS.index(ones) if ones else 0)
    return None


def counts(text):
    """The project and domain counts a sentence states, in English or Chinese; None where it states none."""
    text = re.sub(r"<[^>]+>", " ", text)
    projects = re.search(rf"\b({COUNT_WORD})\s+projects?\b|({COUNT_WORD})\s*个项目", text)
    domains = re.search(rf"\b({COUNT_WORD})\s+(?:research\s+)?domains\b|({COUNT_WORD})\s*个(?:研究)?领域", text)
    pick = lambda m: (m.group(1) or m.group(2)) if m else None
    return pick(projects), pick(domains)


def quoted(cell):
    """The speedups a table cell states (numbers followed by ×), from its bold parts if it has any."""
    bold = re.findall(r"\*\*(.+?)\*\*", cell)
    found = []
    for lo, hi in SPEEDUP.findall(" ".join(bold) if bold else cell):
        found += [lo, hi] if hi else [lo]
    return found


def places(number):
    text = number if isinstance(number, str) else repr(number)
    return len(text.split(".")[1]) if "." in text else 0


def rounded(number, digits):
    return Decimal(str(number)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def agrees(stated, value, label):
    """A stated number agrees with a speedup if both round to the same digits at the stated precision (at most
    the precision PROJECTS gives): 1.8570× and 1.86× both agree with 1.857."""
    digits = min(places(stated), max(places(value), places(label)))
    return rounded(stated, digits) == rounded(value, digits)


def key(name):
    """A project name reduced for matching: Faster-LLaVA, LLaVA; Original 3DGS, 3DGS; PIDG (module), PIDG."""
    name = re.sub(r"\(.*?\)|（.*?）", "", name).strip().casefold()
    name = re.sub(r"^(faster[-_ ]|original )", "", name)
    return re.sub(r"[^0-9a-z一-鿿]", "", name)


def link_text(cell):
    """The first link text in a markdown cell, or its plain text."""
    m = re.search(r"\[([^\]]+)\]\(", cell)
    return (m.group(1) if m else re.sub(r"[*_`]", "", cell)).strip()


def estimate(text):
    return bool(re.search(r"\best\.|\bestimate|估算|估计", text, re.I))


def community(text):
    return bool(re.search(r"\[@[^\]]+\]\(", text))


def slug(heading):
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def line_of(lines, needle):
    return next((i + 1 for i, line in enumerate(lines) if needle in line), None)


# ---------------------------------------------------------------- PROJECTS and the other Python literals

def literals(path, *names):
    """Top-level literal assignments of a Python file, read without running it: name -> (value, node)."""
    found, assigned = {}, set()
    for node in ast.parse(path.read_text(encoding="utf-8"), str(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                assigned.add(name)
                try:
                    found[name] = (ast.literal_eval(node.value), node.value)
                except ValueError:
                    error(path, node.lineno, f"{name} must be a plain literal so it can be read without running the file")
    for name in set(names) - assigned:
        error(path, None, f"no top-level {name} = … assignment")
    return found


class Project:
    def __init__(self, row, line):
        self.name, self.domain, value, self.label, self.est, self.validation = row
        self.line = line
        self.lo, self.hi = value if isinstance(value, (tuple, list)) else (value, value)
        stated = [n for pair in SPEEDUP.findall(self.label) for n in pair if n]
        self.label_lo, self.label_hi = (stated[0], stated[-1]) if stated else ("", "")

    def matches(self, stated):
        """Whether a cell's stated speedups agree: a range by its two ends, a single value by any one number."""
        if not stated:
            return False
        if self.hi > self.lo:
            return (agrees(min(stated, key=Decimal), self.lo, self.label_lo)
                    and agrees(max(stated, key=Decimal), self.hi, self.label_hi))
        return any(agrees(s, self.lo, self.label_lo) for s in stated)

    def where(self):
        return f"PROJECTS row at {FIGURES.relative_to(ROOT).as_posix()}:{self.line}"


def load_projects():
    data = literals(FIGURES, "DOMAINS", "PROJECTS", "COMMUNITY", "FEATURED", "SHOWCASE", "TEXT")
    if len(data) < 6:
        return None
    domains, (rows, rows_node) = data["DOMAINS"][0], data["PROJECTS"]
    community_names, featured_names, showcase, text = data["COMMUNITY"][0], data["FEATURED"][0], data["SHOWCASE"][0], data["TEXT"][0]
    projects, seen = [], set()
    for row, node in zip(rows, rows_node.elts):
        if not (isinstance(row, tuple) and len(row) == 6):
            error(FIGURES, node.lineno, "a PROJECTS row has six fields: (name, domain, speedup, label, estimate, validation)")
            continue
        value = row[2]
        number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        if not (number(value) or (isinstance(value, tuple) and len(value) == 2 and all(map(number, value)) and value[0] <= value[1])):
            error(FIGURES, node.lineno, f"{row[0]}: the speedup is a number, or a (low, high) pair for a range")
            continue
        p = Project(row, node.lineno)
        if p.name in seen:
            error(FIGURES, p.line, f"{p.name} is in PROJECTS twice")
        seen.add(p.name)
        if p.domain not in domains:
            error(FIGURES, p.line, f"{p.name}: domain {p.domain!r} is not in DOMAINS ({', '.join(domains)})")
        if p.validation not in text["en"]["valid"]:
            error(FIGURES, p.line, f"{p.name}: validation {p.validation!r} is not one of {', '.join(text['en']['valid'])}")
        if not isinstance(p.est, bool):
            error(FIGURES, p.line, f"{p.name}: the estimate field is True or False")
        stated = [n for pair in SPEEDUP.findall(p.label) for n in pair if n]
        if len(stated) != (1 if p.hi == p.lo else 2) or not all(rounded(v, places(s)) == Decimal(s) for v, s in zip((p.lo, p.hi), stated)):
            want = f"{p.lo}" if p.hi == p.lo else f"{p.lo}–{p.hi}"
            error(FIGURES, p.line, f"{p.name}: label {p.label!r} does not round from its speedup {want}")
        projects.append(p)
    for a, b in zip(projects, projects[1:]):
        if b.hi > a.hi:
            error(FIGURES, b.line, f"PROJECTS is sorted by speedup (the top of a range): {b.name} ({b.label}) comes after {a.name} ({a.label})")
    names = {p.name for p in projects}
    for name in sorted(set(community_names) - names):
        error(FIGURES, data["COMMUNITY"][1].lineno, f"COMMUNITY names {name}, which has no PROJECTS row")
    for p in projects:
        p.community = p.name in community_names
    by_name = {p.name: p for p in projects}
    for row, node in zip(showcase, data["SHOWCASE"][1].elts):
        p = by_name.get(row[0]) if isinstance(row, tuple) and len(row) == 9 else None
        if p is None:
            error(FIGURES, node.lineno, f"SHOWCASE row {row[0] if isinstance(row, tuple) else row!r}: expected nine fields and a name that has a PROJECTS row")
        elif row[1] != p.domain or row[6] != p.est:
            error(FIGURES, node.lineno, f"SHOWCASE {row[0]}: domain and estimate mark must match its {p.where()}")
    used = {p.domain for p in projects}
    for k in domains:
        if k not in used:
            error(FIGURES, line_of(FIGURES.read_text(encoding="utf-8").splitlines(), f'"{k}":'),
                  f"DOMAINS has {k!r} but no PROJECTS row uses it; the leaderboard legend would show an empty domain")
    for name in sorted(set(featured_names) - names):
        error(FIGURES, data["FEATURED"][1].lineno, f"FEATURED names {name}, which has no PROJECTS row")
    featured = [p for p in projects if p.name in set(featured_names)]
    return domains, projects, featured, len(showcase), {s[4][0] for s in showcase} | {s[4][1] for s in showcase}


# ---------------------------------------------------------------- comparing one listing with PROJECTS

def compare(path, line, where, listed, projects, everyone, speedups=None, ests=None, communities=None):
    """Check the projects one listing names for a domain. `listed` is [(name, line)]; the optional dicts map a
    listed index to its speedup cell, estimate mark and community mark."""
    pairs, left = {}, list(projects)
    for i, (name, _) in enumerate(listed):
        hit = next((p for p in left if key(p.name) == key(name)), None)
        if hit:
            pairs[i] = hit
            left.remove(hit)
    for i, (name, _) in enumerate(listed):
        if i in pairs or not key(name):
            continue
        hits = [p for p in left if key(p.name).startswith(key(name)) or key(name).startswith(key(p.name))]
        if len(hits) == 1:
            pairs[i] = hits[0]
            left.remove(hits[0])
    for i, (name, row_line) in enumerate(listed):
        p = pairs.get(i)
        if p is None:
            other = next((q for q in everyone if key(q.name) == key(name)), None)
            extra = f"; PROJECTS has it under {other.domain!r}" if other else ""
            error(path, row_line or line, f"{where} lists {name}, which has no PROJECTS row in this domain{extra}")
            continue
        if speedups is not None:
            cell = speedups.get(i, "")
            if not p.matches(quoted(cell)):
                error(path, row_line or line, f"{where}, {name}: speedup expected {p.label} ({p.where()}), found {cell.strip() or 'none'}")
        if ests is not None and ests.get(i) != p.est:
            mark = "an estimate mark (est.)" if p.est else "no estimate mark"
            error(path, row_line or line, f"{where}, {name}: expected {mark}, as in its {p.where()}")
        if communities is not None and communities.get(i) != p.community:
            if p.community:
                error(path, row_line or line, f"{where}, {name}: expected the contributor's handle ([@user](…)), since COMMUNITY lists it")
            else:
                error(path, row_line or line, f"{where}, {name}: credits a contributor, but COMMUNITY in {FIGURES.relative_to(ROOT).as_posix()} does not list it")
    for p in left:
        error(path, line, f"{where} does not list {p.name} ({p.where()})")


def compare_count(path, line, what, stated, expected):
    if stated is None:
        error(path, line, f"{what}: no count found, expected {expected}")
    elif to_int(stated) != expected:
        error(path, line, f"{what}: expected {expected}, found {stated}")


# ---------------------------------------------------------------- the READMEs

SUMMARY = re.compile(rf"<summary><strong>(.+?)</strong>\s*·\s*({COUNT_WORD})\s*(?:projects?|个项目)\s*[—–-]\s*(.*?)</summary>")


def table_rows(lines, start, stop):
    """(line number, cells) of the body rows of the first markdown table in lines[start:stop]."""
    rows, body = [], False
    for i in range(start, stop):
        line = lines[i].strip()
        if not line.startswith("|"):
            if body:
                break
            continue
        if re.fullmatch(r"\|[\s:|-]+\|", line):
            body = True
            continue
        if body:
            rows.append((i + 1, [c.strip() for c in line.strip("|").split("|")]))
    return rows


def domain_key(name, domains, lang):
    for k, (_, en, zh) in domains.items():
        if name.casefold() in (en.casefold(), zh.casefold()):
            return k
    return None


def check_readme(lang, domains, projects, featured, n_showcase, showcase_times, reports):
    path = READMES[lang]
    lines = path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    n, d = len(projects), len({p.domain for p in projects})
    chart_rows = featured or projects
    top, bottom = chart_rows[0], chart_rows[-1]

    # highlights card alt text
    m = re.search(r'card-results-(?:en|zh)\.png"\s+alt="([^"]*)"', text)
    if m:
        ln = text[:m.start()].count("\n") + 1
        alt = m.group(1)
        pc, dc = counts(alt)
        compare_count(path, ln, "results card alt text, projects", pc, n)
        compare_count(path, ln, "results card alt text, domains", dc, d)
        stated = quoted(alt)
        best = max(projects, key=lambda p: p.hi)
        if not stated or not agrees(stated[0], best.hi, best.label_hi):
            error(path, ln, f"results card alt text: top speedup expected {best.label_hi}× ({best.name}), found {stated[0] + '×' if stated else 'none'}")
    else:
        error(path, None, "no image of the results card (card-results-*.png) with an alt text")

    # leaderboard alt text: count, top and bottom
    m = re.search(r'results-overview(?:\.zh-CN)?\.svg"\s+alt="([^"]*)"', text)
    if m:
        ln = text[:m.start()].count("\n") + 1
        alt = m.group(1)
        compare_count(path, ln, "leaderboard alt text, projects", counts(alt)[0], n)
        ends = re.findall(rf"({NUM})×\s*[（(]([^)）]+)[)）]", alt)
        if len(ends) != 2:
            error(path, ln, "leaderboard alt text: expected 'from <top>× (<name>) to <bottom>× (<name>)'")
        else:
            for (value, name), p, end, label in ((ends[0], top, top.hi, top.label_hi), (ends[1], bottom, bottom.lo, bottom.label_lo)):
                if key(name) != key(p.name) or not agrees(value, end, label):
                    error(path, ln, f"leaderboard alt text: expected {label}× ({p.name}), found {value}× ({name})")
    else:
        error(path, None, "no leaderboard image (results-overview*.svg) with an alt text")

    # baseline vs optimized alt text
    m = re.search(r'results-time(?:\.zh-CN)?\.svg"\s+alt="([^"]*)"', text)
    if m:
        ln = text[:m.start()].count("\n") + 1
        alt = m.group(1)
        compare_count(path, ln, "time chart alt text, projects", counts(alt)[0], n_showcase)
        for t in re.findall(r"\d[\d,]*(?:\.\d+)?\s?(?:ms|min|s|h)\b", alt):
            if t not in showcase_times:
                error(path, ln, f"time chart alt text quotes {t}, which is not a time in SHOWCASE")

    # repository layout
    ln = line_of(lines, "](docs/results)")
    if ln:
        compare_count(path, ln, "repository layout, docs/results/ projects", counts(lines[ln - 1])[0], n)

    # domain blocks
    seen, total = {}, 0
    for i, line in enumerate(lines):
        m = SUMMARY.search(line)
        if not m:
            continue
        name, count, names = m.groups()
        k = domain_key(name, domains, lang)
        where = f"{name} block"
        if k is None:
            error(path, i + 1, f"domain {name!r} matches no name in DOMAINS ({FIGURES.relative_to(ROOT).as_posix()})")
            continue
        if k in seen:
            error(path, i + 1, f"domain {name!r} has two blocks")
        stop = next((j for j in range(i, len(lines)) if "</details>" in lines[j]), len(lines))
        seen[k] = i + 1
        mine = [p for p in projects if p.domain == k]
        listed = [s.strip() for s in re.split(r"[,，、]", names) if s.strip()]
        total += to_int(count) or 0
        compare_count(path, i + 1, f"{where}, project count", count, len(mine))
        if to_int(count) != len(listed):
            error(path, i + 1, f"{where}: says {count} projects but names {len(listed)}")
        compare(path, i + 1, f"{where} summary", [(s, i + 1) for s in listed], mine, projects)
        rows = table_rows(lines, i + 1, stop)
        compare(path, i + 1, f"{where} table", [(link_text(c[0]), ln) for ln, c in rows], mine, projects,
                speedups={j: c[-1] for j, (_, c) in enumerate(rows)},
                ests={j: estimate(c[-1]) for j, (_, c) in enumerate(rows)},
                communities={j: community(c[0]) for j, (_, c) in enumerate(rows)})
        report = re.search(r"\]\((docs/results/[^)#\s]+\.md)", "\n".join(lines[i:stop]))
        if not report:
            error(path, i + 1, f"{where}: no link to its report in docs/results/")
        else:
            target = ROOT / report.group(1)
            if reports.setdefault(k, target) != target:
                error(path, i + 1, f"{where}: links {report.group(1)}, but another listing links {reports[k].relative_to(ROOT).as_posix()}")
    for k in sorted({p.domain for p in projects} - set(seen)):
        error(path, None, f"no block for domain {domains[k][1 if lang == 'en' else 2]!r} ({', '.join(p.name for p in projects if p.domain == k)})")
    if seen and total != n:
        error(path, min(seen.values()), f"the domain blocks add up to {total} projects, PROJECTS has {n}")


# ---------------------------------------------------------------- docs/results

def check_index(domains, projects, reports):
    lines = INDEX.read_text(encoding="utf-8").splitlines()
    n, d = len(projects), len({p.domain for p in projects})
    ln = next((i + 1 for i, l in enumerate(lines) if counts(l)[0] and counts(l)[1]), None)
    if ln:
        pc, dc = counts(lines[ln - 1])
        compare_count(INDEX, ln, "project count", pc, n)
        compare_count(INDEX, ln, "domain count", dc, d)
    else:
        error(INDEX, None, f"no '{n} projects · {d} research domains' line")
    seen = set()
    for row_line, cells in table_rows(lines, 0, len(lines)):
        if len(cells) < 3:
            continue
        k = domain_key(cells[0], domains, "en")
        if k is None:
            error(INDEX, row_line, f"domain {cells[0]!r} matches no name in DOMAINS")
            continue
        seen.add(k)
        items = [s.strip() for s in cells[1].split(", ") if s.strip()]
        compare(INDEX, row_line, f"{cells[0]} row", [(link_text(s), row_line) for s in items],
                [p for p in projects if p.domain == k], projects,
                communities={j: community(s) for j, s in enumerate(items)})
        report = re.search(r"\]\(([^)#\s]+\.md)", cells[2])
        if not report:
            error(INDEX, row_line, f"{cells[0]} row: no link to its report")
        else:
            target = (INDEX.parent / report.group(1)).resolve()
            if reports.setdefault(k, target) != target:
                error(INDEX, row_line, f"{cells[0]} row: links {report.group(1)}, but README.md links {reports[k].relative_to(ROOT).as_posix()}")
    for k in sorted({p.domain for p in projects} - seen):
        error(INDEX, None, f"no row for domain {domains[k][1]!r}")


def check_report(k, path, domains, projects):
    if not path.is_file():
        error(READMES["en"], None, f"report {path.relative_to(ROOT).as_posix()} for {domains[k][1]!r} does not exist")
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    mine = [p for p in projects if p.domain == k]
    title = next(((i + 1, l[2:].strip()) for i, l in enumerate(lines) if l.startswith("# ")), None)
    if not title or domain_key(title[1], domains, "en") != k:
        error(path, title[0] if title else None, f"title expected '# {domains[k][1]}' (any letter case), found {title[1] if title else 'none'}")
    headings = [(i, re.sub(r"^#+\s*", "", l)) for i, l in enumerate(lines) if re.match(r"#{1,6}\s", l)]
    anchors = {slug(h) for _, h in headings}
    sections = []
    for i, h in headings:
        if not lines[i].startswith("## "):
            continue
        stop = next((x for x, l in enumerate(lines) if x > i and l.startswith("## ")), len(lines))
        row = next(((x + 1, l) for x, l in enumerate(lines[i:stop], i) if re.match(r"\|\s*Speedup\s*\|", l)), None)
        if row:
            sections.append((h, i + 1, row))
    compare(path, sections[0][1] if sections else None, "sections", [(h, ln) for h, ln, _ in sections], mine, projects,
            speedups={j: s[2][1].strip().strip("|").split("|", 1)[1] for j, s in enumerate(sections)},
            ests={j: estimate(s[2][1]) for j, s in enumerate(sections)})
    ln = next((i + 1 for i, l in enumerate(lines) if re.match(rf"({COUNT_WORD})\s+projects?\b", l)), None)
    if ln is None:
        error(path, None, f"no '{len(mine)} projects · …' line under the title")
        return
    line = lines[ln - 1]
    compare_count(path, ln, "project count", counts(line)[0], len(mine))
    links = re.findall(r"\[([^\]]+)\]\(#([^)]+)\)", line)
    compare(path, ln, "project list", [(t, ln) for t, _ in links], mine, projects)
    for t, anchor in links:
        if anchor not in anchors:
            error(path, ln, f"project list: link #{anchor} ({t}) matches no heading")


# ---------------------------------------------------------------- the results card in render.py

def check_card(domains, projects):
    data = literals(RENDER, "DOMAINS", "T")
    if len(data) < 2:
        return
    lines = RENDER.read_text(encoding="utf-8").splitlines()
    n, d = len(projects), len({p.domain for p in projects})
    best = max(projects, key=lambda p: p.hi)
    for lang, t in data["T"][0].items():
        card = next((c for c in t.get("cards", []) if c[0] == "results"), None)
        if card is None:
            error(RENDER, None, f"T[{lang!r}] has no results card")
            continue
        _, _, _, title, body, _ = card
        ln = line_of(lines, title[:20])
        compare_count(RENDER, ln, f"results card ({lang}) title, domains", counts(title)[1], d)
        stated = quoted(title)
        if not stated or not agrees(stated[0], best.hi, best.label_hi):
            error(RENDER, ln, f"results card ({lang}) title: top speedup expected {best.label_hi}× ({best.name}), found {stated[0] + '×' if stated else 'none'}")
        compare_count(RENDER, line_of(lines, body[:20]) or ln, f"results card ({lang}) text, projects", counts(body)[0], n)
    tiles, node = data["DOMAINS"]
    seen = set()
    for tile, tile_node in zip(tiles, node.elts):
        k, color, _, _, name, speedup = tile
        ln = tile_node.lineno
        if k not in domains:
            error(RENDER, ln, f"results card tile {k!r} is not a domain in DOMAINS of {FIGURES.relative_to(ROOT).as_posix()}")
            continue
        if k in seen:
            error(RENDER, ln, f"results card has two tiles for {k!r}")
        seen.add(k)
        if color.lower() != domains[k][0].lower():
            error(RENDER, ln, f"results card tile {k!r}: color expected {domains[k][0]} (DOMAINS), found {color}")
        mine = [p for p in projects if p.domain == k]
        p = next((q for q in mine if key(q.name) == key(name)), None)
        if p is None:
            error(RENDER, ln, f"results card tile {k!r}: {name} has no PROJECTS row in this domain")
            continue
        stated = quoted(speedup)
        if not stated or not (agrees(stated[0], p.hi, p.label_hi) or agrees(stated[0], p.lo, p.label_lo)):
            error(RENDER, ln, f"results card tile {k!r}: speedup expected {p.label} ({p.where()}), found {speedup}")
        lead = max(mine, key=lambda q: q.hi)
        if lead is not p and lead.hi > p.hi:
            note(RENDER, ln, f"results card tile {k!r} features {name} ({speedup}); the domain's top speedup is {lead.name} ({lead.label})")
    for k in sorted({p.domain for p in projects} - seen):
        error(RENDER, line_of(lines, "DOMAINS = ["), f"results card has no tile for domain {k!r}")


# ----------------------------------------------------------------

def main():
    loaded, projects = load_projects(), []
    if loaded:
        domains, projects, featured, n_showcase, showcase_times = loaded
        if projects:
            reports = {}
            for lang in READMES:
                check_readme(lang, domains, projects, featured, n_showcase, showcase_times, reports)
            check_index(domains, projects, reports)
            for k, path in reports.items():
                check_report(k, path, domains, projects)
            check_card(domains, projects)
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    esc = lambda s: s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    for kind, items in (("note", notes), ("error", errors)):
        for path, line, message in sorted(items):
            print(f"{path}:{line}: {kind}: {message}")
            if annotate and kind == "error":
                print(f"::error file={path},line={line}::{esc(message)}")
    if errors:
        print(f"\n{len(errors)} disagreement(s). PROJECTS in {FIGURES.relative_to(ROOT).as_posix()} is the reference; "
              "see CONTRIBUTING.md (The pull request) for every place a case is listed.")
        sys.exit(1)
    print(f"The results agree: {len(projects)} projects in {len({p.domain for p in projects})} domains.")


if __name__ == "__main__":
    main()
