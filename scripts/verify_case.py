#!/usr/bin/env python3
"""Check a case submission against the records its repository commits. CPU only, standard library only.

  python3 scripts/verify_case.py --repo https://github.com/you/Faster-Project [--commit <judged commit>]
      [--issue-body issue.md] [--out-json report.json] [--out-md report.md]

--repo is a public GitHub URL (cloned into --workdir) or a local git checkout (read, never modified). The records are
read at --evidence-ref (default: the repository's default branch; if it holds no records, the branch that holds the
most). --issue-body is the case issue's Markdown: it supplies the repository, the judged commit and the reported
speedup when the flags do not.

One row per check, each PASS, MISMATCH, NOT FOUND (the repository has nothing to check), NOT APPLICABLE (the check
does not apply, e.g. no trajectory gate on a bitwise N0 case) or NOT AVAILABLE (this verifier cannot compute it).
Every row says what it found, so "nothing wrong" and "nothing checked" read differently. The checks:

  judge manifest     every line of every committed judge.sha256 recomputed: matched / total, mismatches listed
  evaluator_sha256   recomputed from the committed judge files; compared with check.json, task/formulation.json and
                     the issue
  source_digest      the candidate tree digest recomputed from the judged commit's tree; compared with check.json
  final check        check.json: status PASS, final, not quick / n1 / skip_timing, tier N2 or below
  speedup            check.json's speedup against the numbers the issue reports
  gate 3             numerics.trajectory.bound(frozen, candidate recordings, k=3) recomputed with this
                     repository's numerics and compared with the committed trajectory report
  trajectory sigma   the frozen sigma recomputed from the committed reference recordings
  calibration        this repository's numerics.trajectory.leave_one_out on the declared variant and control
                     trajectories, when that function exists
  agent trace        full WORK_LOG.md plus at least one valid sanitized raw agent session trace (*.jsonl or *.jsonl.gz)

Nothing from the case repository is imported or executed. Its JSON is parsed, its files are hashed, and its Python
sources are only parsed with `ast` to read literal constants (skip sets, file lists). See EVALUATOR_FORMS for why the
digests are recomputed by reimplementation rather than by running the case's own functions.
"""
import argparse
import ast
import functools
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]          # this repository: its numerics/ and tasks/
SCHEMA = 'rba-case-verify@1'
PASS, MISMATCH, NOT_FOUND, NOT_APPLICABLE, NOT_AVAILABLE = (
    'PASS', 'MISMATCH', 'NOT FOUND', 'NOT APPLICABLE', 'NOT AVAILABLE')
STATUSES = (PASS, MISMATCH, NOT_FOUND, NOT_APPLICABLE, NOT_AVAILABLE)
TIERS = ['N0', 'N1', 'N2', 'N3', 'N4', 'N5']
HEX64 = re.compile(r'\b[0-9a-f]{64}\b')
GITHUB_URL = re.compile(r'https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?=[/\s)\]>#?]|$)')
MAX_JSON_BYTES = 64 << 20
MAX_PY_BYTES = 4 << 20
MAX_SEARCH_COMMITS = 400


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


@functools.lru_cache(maxsize=None)
def sha256_path(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def parts_key(rel):
    """Sort key of pathlib's `sorted(tree.rglob('*'))`: paths compare by their components."""
    return tuple(str(rel).split('/'))


def row(name, status, summary, **details):
    assert status in STATUSES, status
    return {'check': name, 'status': status, 'summary': summary, 'details': details}


# ---------------------------------------------------------------- the issue

def parse_issue(body):
    """The case-submission form's fields: '### Label' headings, each followed by its value."""
    fields, label, lines = {}, None, []
    for line in (body or '').splitlines():
        m = re.match(r'^###\s+(.+?)\s*$', line)
        if m:
            if label is not None:
                fields[label] = '\n'.join(lines).strip()
            label, lines = m.group(1), []
        elif label is not None:
            lines.append(line)
    if label is not None:
        fields[label] = '\n'.join(lines).strip()
    fields = {k: ('' if v == '_No response_' else v) for k, v in fields.items()}
    out = {'fields': sorted(fields), 'repository': None, 'commit': None, 'speedups': [], 'evaluator_mentions': [],
           'source_digest_mentions': []}
    optimized = fields.get('Optimized repository', '')
    m = GITHUB_URL.search(optimized)
    if m:
        out['repository'] = f'https://github.com/{m.group(1)}/{m.group(2)}'
    commit_field = fields.get('Judged commit', '')
    m = (re.search(r'\b([0-9a-f]{7,40})\b', commit_field)
         or re.search(r'(?:@\s*|/tree/|/commit/)([0-9a-f]{7,40})\b', optimized))
    if m:
        out['commit'] = m.group(1)
    out['speedups'] = reported_speedups(fields.get('Speedup', ''))
    # hashes quoted after "evaluator" or "source_digest", on the same line and before the other keyword
    text, keywords = body or '', {'evaluator_mentions': r'evaluator', 'source_digest_mentions': r'source[_ ]digest'}
    for kind, word in keywords.items():
        found = set()
        for m in re.finditer(word, text, re.I):
            window = text[m.end():m.end() + 240].split('\n')[0]
            other = [re.search(w, window, re.I) for k, w in keywords.items() if k != kind]
            window = window[:min([o.start() for o in other if o] + [len(window)])]
            for h in re.finditer(r'\b([0-9a-f]{8,64})(?:(?:\.\.\.|…)([0-9a-f]*))?', window):
                if len(h.group(1)) == 64 or h.group(0) != h.group(1):
                    found.add((h.group(1), h.group(2) or ''))
        out[kind] = [{'prefix': p, 'suffix': x} for p, x in sorted(found)]
    return out


def reported_speedups(text):
    """Numbers the Speedup field reports as ratios ('2.62×', '1.57–2.18×', '3.0742x'), in order, with decimals."""
    text = text.replace('*', '')
    out = []
    for m in re.finditer(r'(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?\s*(?:×|x\b|X\b)', text):
        for g in (m.group(1), m.group(2)):
            if g:
                value = float(g)
                if 0 < value < 1000 and (value, g) not in [(o['value'], o['text']) for o in out]:
                    out.append({'value': value, 'text': g, 'decimals': len(g.split('.')[1]) if '.' in g else 0})
    return out


def mention_matches(mention, value):
    return value.startswith(mention['prefix']) and value.endswith(mention['suffix'])


# ---------------------------------------------------------------- the repository

class Git:
    """Read-only access to a clone through git plumbing: no checkout, no hooks, no filters, no symlinks."""

    # No prompts, no LFS downloads, and neither the system's nor the user's git configuration (url rewrites).
    ENV = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1', GIT_CONFIG_NOSYSTEM='1',
               GIT_CONFIG_GLOBAL=os.devnull)

    def __init__(self, path):
        self.path = Path(path)
        self._cat = None
        self._digests = {}

    def run(self, *args, check=True, timeout=600):
        r = subprocess.run(['git', '-c', 'safe.directory=*', '-c', 'core.symlinks=false', '-C', str(self.path),
                            *args], capture_output=True, env=self.ENV, timeout=timeout)
        if check and r.returncode:
            raise RuntimeError(f'git {" ".join(args)}: {r.stderr.decode(errors="replace").strip()[:300]}')
        return r.stdout.decode(errors='replace') if r.returncode == 0 else None

    def resolve(self, ref):
        out = self.run('rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}', check=False)
        return out.strip() if out else None

    def entries(self, commit):
        """[(path, oid)] of the commit's regular files, sorted like pathlib; symlinks and submodules left out."""
        out = self.run('ls-tree', '-r', '-z', '--full-tree', commit)
        files = []
        for item in out.split('\0'):
            if not item:
                continue
            meta, path = item.split('\t', 1)
            mode, kind, oid = meta.split()
            if kind == 'blob' and mode in ('100644', '100755'):
                files.append((path, oid))
        return sorted(files, key=lambda e: parts_key(e[0]))

    def blob(self, oid):
        if self._cat is None:
            self._cat = subprocess.Popen(['git', '-c', 'safe.directory=*', '-C', str(self.path), 'cat-file', '--batch'],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self.ENV)
        self._cat.stdin.write(oid.encode() + b'\n')
        self._cat.stdin.flush()
        header = self._cat.stdout.readline().split()
        if len(header) != 3:
            raise RuntimeError(f'git cat-file: no object {oid}')
        size = int(header[2])
        data = self._cat.stdout.read(size)
        self._cat.stdout.read(1)
        return data

    def digest(self, oid):
        if oid not in self._digests:
            self._digests[oid] = sha256_bytes(self.blob(oid))
        return self._digests[oid]

    def materialize(self, commit, dest):
        """Write the commit's regular files under dest, byte for byte (no attributes or filters applied)."""
        for path, oid in self.entries(commit):
            parts = path.split('/')
            if any(p in ('', '.', '..', '.git') for p in parts):
                continue
            target = Path(dest, *parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.blob(oid))
        return Path(dest)

    def close(self):
        if self._cat is not None:
            self._cat.stdin.close()
            self._cat.stdout.close()
            self._cat.wait()
            self._cat = None


def clone(url, dest):
    m = GITHUB_URL.fullmatch(url.rstrip('/'))
    if not m:
        raise SystemExit(f'{url}: only https://github.com/<owner>/<repo> URLs are cloned; give a local path otherwise')
    env = Git.ENV
    # --no-checkout: the records are read through git plumbing, so nothing of the case is ever written as a working
    # tree with its attributes, filters or symlinks; protocol.allow=never keeps git on https.
    r = subprocess.run(['git', '-c', 'protocol.allow=never', '-c', 'protocol.https.allow=always', 'clone',
                        '--quiet', '--no-checkout', f'https://github.com/{m.group(1)}/{m.group(2)}.git', str(dest)],
                       capture_output=True, env=env, timeout=1800)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors='replace').strip().splitlines()[-1:] or f'git exit {r.returncode}')
    return dest


def evidence_counts(git, commit):
    names = [p for p, _ in git.entries(commit)]
    return sum(1 for p in names if p.endswith('judge.sha256') or (p.endswith('.json') and (
        'check' in PurePosixPath(p).name or PurePosixPath(p).name.startswith('frozen')
        or PurePosixPath(p).name == 'formulation.json')))


def choose_evidence_ref(git, requested):
    if requested:
        commit = git.resolve(requested)
        if not commit:
            raise SystemExit(f'--evidence-ref {requested}: not found')
        return requested, commit, None
    head = git.resolve('HEAD')
    if head and evidence_counts(git, head):
        return 'HEAD', head, None
    refs = (git.run('for-each-ref', '--format=%(refname:short)', 'refs/remotes', 'refs/heads') or '').split()
    best = None
    for ref in refs:
        if ref.endswith('/HEAD'):
            continue
        commit = git.resolve(ref)
        n = evidence_counts(git, commit) if commit else 0
        if n and (best is None or n > best[2]):
            best = (ref, commit, n)
    if best:
        return best[0], best[1], f'the default branch holds no records; read them from {best[0]}'
    return 'HEAD', head, None


# ---------------------------------------------------------------- what the records contain

class Evidence:
    """The checked-out records, classified by schema and file name (never by location)."""

    def __init__(self, root):
        self.root = Path(root)
        self.checks, self.formulations, self.frozen, self.reports, self.loo_reports = [], [], [], [], []
        self.specs, self.manifests, self.other_traj_schemas = [], [], {}
        self.work_logs, self.supervisors, self.trace_summaries, self.trace_jsons, self.session_candidates = [], [], [], [], []
        self.traj_dirs = {}                    # dir -> number of numerics-trajectory@1 files directly in it
        self.files = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d != '.git')
            for name in sorted(filenames):
                p = Path(dirpath, name)
                if p.is_symlink() or not p.is_file():
                    continue
                rel = p.relative_to(self.root).as_posix()
                self.files.append(rel)
                lname = name.lower()
                if name == 'judge.sha256':
                    self.manifests.append(rel)
                if lname == 'work_log.md':
                    self.work_logs.append(rel)
                elif lname == 'supervisor.md':
                    self.supervisors.append(rel)
                elif lname == 'trace.md':
                    self.trace_summaries.append(rel)
                if (lname.endswith('.jsonl') or lname.endswith('.jsonl.gz')) and p.stat().st_size <= MAX_JSON_BYTES:
                    self.session_candidates.append(rel)
                if name.endswith('.json') and p.stat().st_size <= MAX_JSON_BYTES:
                    self._classify(rel, p)

    def _classify(self, rel, p):
        try:
            d = json.loads(p.read_text())
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(d, dict):
            return
        schema = d.get('schema')
        parent = PurePosixPath(rel).parent.as_posix()
        if schema == 'numerics-trajectory@1':
            self.traj_dirs[parent] = self.traj_dirs.get(parent, 0) + 1
        elif schema == 'numerics-trajectory-frozen@2':
            self.frozen.append((rel, d))
        elif schema == 'numerics-trajectory-loo@1':
            self.loo_reports.append((rel, d))
        elif schema == 'rba-trace@1':
            self.trace_jsons.append((rel, d))
        elif isinstance(schema, str) and 'traj' in schema:
            self.other_traj_schemas.setdefault(schema, []).append(rel)
        if 'status' in d and 'evaluator_sha256' in d and any(k in d for k in ('performance', 'correctness', 'final')):
            self.checks.append((rel, d))
        if PurePosixPath(rel).name == 'formulation.json' and isinstance(d.get('evaluator_sha256'), str):
            self.formulations.append((rel, d))
        if {'sigma_k', 'endpoints', 'verdict'} <= set(d) and isinstance(d['endpoints'], dict):
            self.reports.append((rel, d))
        if schema is None and isinstance(d.get('endpoints'), list) and d['endpoints'] and all(
                isinstance(e, dict) and {'name', 'loss', 'steps'} <= set(e) for e in d['endpoints']):
            self.specs.append((rel, d))

    def path(self, rel):
        return self.root / rel


def inside(root, p):
    """p, a path the records name, stays within root (no '..' or absolute path out of the records)."""
    root = os.path.realpath(root)
    return os.path.realpath(p).startswith(root + os.sep)


def is_under(rel, directory):
    directory = directory.strip('/')
    return directory in ('', '.') or rel == directory or rel.startswith(directory + '/')


def choose_check(evidence, issue, requested):
    if requested:
        for rel, d in evidence.checks:
            if rel == requested:
                return rel, d
        raise SystemExit(f'--check {requested}: not a check.json-like file in the records')
    if not evidence.checks:
        return None, None
    reported = issue['speedups'] if issue else []

    def score(item):
        rel, d = item
        s = speedup_of(d)
        return (d.get('final') is True, d.get('status') == 'PASS',
                bool(reported and s is not None and speedup_matches(s, reported[:1])),
                bool(reported and s is not None and speedup_matches(s, reported)),
                'final' in rel, str(d.get('finished', '')))
    return max(evidence.checks, key=score)


def speedup_of(check):
    perf = check.get('performance')
    if isinstance(perf, dict):
        for k in ('speedup', 'measured_speedup'):
            if isinstance(perf.get(k), (int, float)):
                return float(perf[k])
    return None


def speedup_matches(value, reported):
    return [r for r in reported if abs(value - r['value']) <= 0.5 * 10 ** -r['decimals'] + 1e-9]


# ---------------------------------------------------------------- static reading of the case's Python

def literal_strings(node):
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)) and node.elts and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
        return [e.value for e in node.elts]
    return None


def function_fingerprint(fn):
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def read_python(path):
    """ast.parse only: string literals and function definitions. Nothing in the file is evaluated."""
    info = {'skip_sets': set(), 'top_skip_sets': set(), 'file_lists': [], 'suffix_sets': set(), 'functions': {}}
    try:
        if path.stat().st_size > MAX_PY_BYTES:
            return info
        tree = ast.parse(path.read_text(errors='replace'))
    except (SyntaxError, ValueError, RecursionError, OSError):
        return info
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            info['functions'][node.name] = {'fingerprint': function_fingerprint(node), 'line': node.lineno,
                                            'calls': sorted({n.func.attr for n in ast.walk(node)
                                                             if isinstance(n, ast.Call)
                                                             and isinstance(n.func, ast.Attribute)})}
            if node.name == 'evaluator_sha256' or 'evaluator' in node.name:
                for n in ast.walk(node):
                    s = literal_strings(n)
                    if s and all(x.startswith('.') for x in s):
                        info['suffix_sets'].add(tuple(s))
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, s = node.targets[0].id, literal_strings(node.value)
            if s and 'SKIP' in name and 'TOP' in name:
                info['top_skip_sets'].add(frozenset(s))
            elif s and 'FILES' in name and all('/' in x or '.' in x for x in s):
                info['file_lists'].append((name, s))
    for n in ast.walk(tree):
        s = literal_strings(n)
        if s and ('.git' in s or '__pycache__' in s):
            info['skip_sets'].add(frozenset(s))
    return info


def merge_python(paths):
    out = {'skip_sets': set(), 'top_skip_sets': set(), 'file_lists': [], 'suffix_sets': set(), 'functions': {}}
    for p in paths:
        info = read_python(p)
        for k in ('skip_sets', 'top_skip_sets', 'suffix_sets'):
            out[k] |= info[k]
        out['file_lists'] += info['file_lists']
        for name, f in info['functions'].items():
            out['functions'].setdefault(name, dict(f, file=str(p)))
    return out


def known_definitions():
    """Fingerprints of evaluator_sha256 / tree_digest in this repository's tasks, and their skip sets."""
    known, skip_sets = {}, set()
    for p in sorted(REPO_ROOT.glob('tasks/**/bench/*.py')):
        info = read_python(p)
        skip_sets |= info['skip_sets']
        task = p.relative_to(REPO_ROOT).parent.parent.as_posix()
        for name in ('evaluator_sha256', 'tree_digest'):
            if name in info['functions']:
                known.setdefault((name, info['functions'][name]['fingerprint']), []).append(task)
    return known, skip_sets


# ---------------------------------------------------------------- evaluator_sha256
#
# EVALUATOR_FORMS. Every task defines evaluator_sha256() and tree_digest() in its own bench (tasks/dmd2 and
# tasks/llava already differ in which bench/ files they cover; self-forcing hashes raw bytes; community cases add
# task/, hash a fixed file list, or take the SHA-256 of a manifest file). The verifier does not import or run the
# case's definition, even in the read-only job: importing a bench runs its module code, and a verdict computed by
# code the contributor wrote could report whatever value that code chooses. Instead it reimplements the forms
# known from this repository's tasks and from accepted cases, parameterized by literal constants read with `ast`
# from the case's sources (skip sets, file lists, suffix tuples), and reports the form that reproduces the recorded
# value. A SHA-256 match under a deterministic file selection shows that the selected committed files are byte for
# byte the ones that were hashed; the row names the form, and whether the case's own function is textually one of
# this repository's, so a reader can compare. A case that takes numerics/ from this repository at a commit instead
# of committing it is tried with every committed version of numerics/ here. When no form reproduces a custom
# definition, the row is NOT AVAILABLE (recompute by hand, or add the form here), never PASS.

def _rglob(base, pattern='*', recursive=True):
    if not base.is_dir():
        return []
    it = base.rglob(pattern) if recursive else base.glob(pattern)
    return sorted((p for p in it if p.is_file() and not p.is_symlink()), key=lambda p: parts_key(p.relative_to(base)))


def evaluator_file_sets(root, info):
    """(description, [files], encoding) for every known form, files in the order the form hashes them."""
    bench, num, task = root / 'bench', root / 'numerics', root / 'task'

    def rel_parts(p):
        return set(p.relative_to(root).parts)
    numerics = {'numerics/**/*.py': _rglob(num, '*.py'), 'numerics/*.py': _rglob(num, '*.py', recursive=False)}
    bench_all = [p for p in _rglob(bench) if '__pycache__' not in rel_parts(p)]
    records = _rglob(bench / 'records', '*.json')
    task_all = [p for p in _rglob(task) if p != task / 'final-evaluation']
    suffix_sets = sorted(info['suffix_sets']) + [s for s in (('.py', '.json', '.yaml'), ('.py', '.json'))
                                                 if s not in info['suffix_sets']]
    excludes = [('ref',), ('records', 'ref'), ('records', 'states')]
    forms = []
    for nkey, nfiles in numerics.items():
        for suffixes in suffix_sets + [None]:
            for excl in excludes:
                sel = [p for p in bench_all if (suffixes is None or p.suffix in suffixes)
                       and not rel_parts(p) & set(excl)]
                for with_records in (True, False):
                    for with_task in (False, True):
                        files = nfiles + sel + (records if with_records else []) + (task_all if with_task else [])
                        what = (f'{nkey}; bench/ files ({"all" if suffixes is None else " ".join(suffixes)}) '
                                f'outside {"/".join(excl)}/' + ('; bench/records/**/*.json' if with_records else '')
                                + ('; task/ except final-evaluation' if with_task else ''))
                        forms.append((what, files, 'lines'))
    # tasks/self-forcing: bench/ then numerics/, raw bytes, records/ and ref/ leaves skipped
    raw = []
    for d in ('bench', 'numerics'):
        for p in _rglob(root / d):
            if '__pycache__' in rel_parts(p) or p.suffix not in ('.py', '.json', '.yaml'):
                continue
            if d == 'bench' and p.parent.name in ('records', 'ref'):
                continue
            raw.append(p)
    forms.append(('bench/ then numerics/ (.py .json .yaml), records/ and ref/ leaves skipped; path + bytes', raw,
                  'raw'))
    for suffixes in suffix_sets:
        top = [p for p in _rglob(bench, recursive=False) if p.suffix in suffixes]
        forms.append((f'bench/* top level ({" ".join(suffixes)}); file name NUL sha256', top, 'name'))
    for name, listed in info['file_lists']:
        files = [root / f for f in listed]
        if not all(inside(root, f) for f in files):
            continue
        for nkey, nfiles in list(numerics.items()) + [('no numerics', [])]:
            forms.append((f'{name} ({len(listed)} files) then {nkey}', files + nfiles, 'lines'))
    return forms


def hash_files(root, files, encoding):
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        if encoding == 'lines':
            h.update(rel.encode() + b'\0' + sha256_path(p).encode() + b'\n')
        elif encoding == 'name':
            h.update(p.name.encode() + b'\0' + sha256_path(p).encode() + b'\n')
        else:
            h.update(rel.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def judge_roots(evidence):
    """Directories that hold a judge: a bench/ directory with Python in it, or a task/formulation.json."""
    roots = set()
    for rel in evidence.files:
        pp = PurePosixPath(rel)
        if pp.suffix == '.py' and pp.parent.name == 'bench':
            roots.add(pp.parent.parent.as_posix())
        if pp.name == 'formulation.json' and pp.parent.name == 'task':
            roots.add(pp.parent.parent.as_posix())
    return sorted(roots, key=lambda r: (r.count('/'), r))


def nearest_root(roots, rel):
    best = None
    for r in roots:
        if is_under(rel, r) and (best is None or len(r) > len(best)):
            best = r
    return best


@functools.lru_cache(maxsize=1)
def numerics_versions():
    """This repository's numerics/ packages: the working copy, then every committed version, newest first. Some cases
    take numerics/ from this repository at a commit instead of committing it (their judge hashes it all the same)."""
    versions, seen = [], set()

    def add(label, files):
        key = frozenset((name, sha256_bytes(data)) for name, data in files.items())
        if files and key not in seen:
            seen.add(key)
            versions.append((label, files))
    working = {p.relative_to(REPO_ROOT / 'numerics').as_posix(): p.read_bytes()
               for p in _rglob(REPO_ROOT / 'numerics') if '__pycache__' not in p.parts}
    add("this repository's numerics/", working)
    g = Git(REPO_ROOT)
    try:
        for c in (g.run('log', '--format=%H', '--', 'numerics', check=False) or '').split():
            files = {path[len('numerics/'):]: g.blob(oid) for path, oid in g.entries(c) if path.startswith('numerics/')}
            add(f"this repository's numerics/ at {c[:7]}", files)
    except (RuntimeError, OSError):
        pass
    finally:
        g.close()
    return tuple(versions)


def search_evaluator(root, info, targets):
    for what, files, encoding in evaluator_file_sets(root, info):
        if files and all(p.is_file() for p in files):
            value = hash_files(root, files, encoding)
            if value in targets:
                return value, what, len(files)
    return None


def check_evaluator(evidence, check_rel, check, issue, known):
    """Rows for evaluator_sha256, and the JSON files whose SHA-256 is the evaluator hash (manifests to verify)."""
    roots = judge_roots(evidence)
    recorded = {}                             # root -> [(source, value)]
    if check is not None and isinstance(check.get('evaluator_sha256'), str):
        r = nearest_root(roots, check_rel)
        recorded.setdefault(r if r is not None else '.', []).append((check_rel, check['evaluator_sha256']))
    for rel, d in evidence.formulations:
        r = nearest_root(roots, rel)
        recorded.setdefault(r if r is not None else '.', []).append((rel, d['evaluator_sha256']))
    if not recorded:
        return [row('evaluator_sha256', NOT_FOUND, 'no check.json or task/formulation.json records an evaluator hash',
                    judge_roots=roots)], []
    rows, json_manifests = [], []
    for root_rel, values in sorted(recorded.items()):
        root = evidence.path(root_rel)
        distinct = sorted({v for _, v in values})
        base = {'root': root_rel, 'recorded': {src: v for src, v in values}}
        mentions = issue['evaluator_mentions'] if issue else []
        issue_problem = None
        if mentions:
            if any(mention_matches(m, v) for m in mentions for v in distinct):
                base['issue'] = 'the issue quotes it'
            else:
                issue_problem = ('the issue quotes ' + ', '.join(m['prefix'][:12] + '…' for m in mentions)
                                 + ', which matches no recorded value')
        info = merge_python(sorted(_rglob(root / 'bench', '*.py', recursive=False) + _rglob(root, '*.py', False)))
        fn = info['functions'].get('evaluator_sha256')
        same = known.get(('evaluator_sha256', fn['fingerprint'])) if fn else None
        if fn:
            loc = f'{Path(fn["file"]).relative_to(evidence.root).as_posix()}:{fn["line"]}'
            base['definition'] = (f'{loc} is identical to {", ".join(same)}' if same else
                                  f"{loc} differs from this repository's tasks")
        label = f'evaluator_sha256 ({root_rel})' if len(recorded) > 1 else 'evaluator_sha256'
        if len(distinct) > 1:
            rows.append(row(label, MISMATCH, 'the recorded values disagree: '
                            + ', '.join(v[:12] + '…' for v in distinct), **base))
            continue
        attempts = [(None, None)]
        if not (root / 'numerics').is_dir():
            attempts += list(numerics_versions())
        reproduced, overlay = None, None
        for overlay, files in attempts:
            if files:
                for name, data in files.items():
                    target = root / 'numerics' / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                sha256_path.cache_clear()
            try:
                reproduced = search_evaluator(root, info, set(distinct))
            finally:
                if files:
                    shutil.rmtree(root / 'numerics')
                    sha256_path.cache_clear()
            if reproduced:
                break
        if reproduced is None:
            overlay = None
            for rel in evidence.files:
                if is_under(rel, root_rel) and sha256_path(evidence.path(rel)) in distinct:
                    reproduced = (distinct[0], f'the SHA-256 of {rel}', 1)
                    json_manifests.append((rel, root_rel))
                    break
        if reproduced:
            value, what, n = reproduced
            if overlay:
                base['numerics_from'] = overlay
            summary = (f'{value[:12]}… reproduced from {n} file(s): {what}'
                       + (f' (numerics/ is not committed; {overlay} reproduces it)' if overlay else '')
                       + (f'; the definition is identical to {", ".join(same)}' if same else ''))
            if issue_problem:
                rows.append(row(label, MISMATCH, summary + '; ' + issue_problem, reproduced_by=what, **base))
            else:
                rows.append(row(label, PASS, summary, reproduced_by=what, **base))
        elif same:
            rows.append(row(label, MISMATCH, f'{distinct[0][:12]}… is not reproduced by the committed files, although '
                            f'the definition is identical to {", ".join(same)}', **base))
        else:
            missing = [d + '/' for d in ('bench', 'numerics') if not (root / d).is_dir()]
            reason = ('the case defines it in a way none of the known forms reproduces' if fn else
                      'no evaluator_sha256() definition found and no known form reproduces it')
            if missing:
                reason += f' ({", ".join(missing)} not committed)'
            rows.append(row(label, NOT_AVAILABLE, f'{distinct[0][:12]}… not recomputed: {reason}; check it by hand',
                            **base))
    return rows, json_manifests


# ---------------------------------------------------------------- judge manifests

def check_manifests(evidence, json_manifests=()):
    """Every judge.sha256, and every JSON file whose SHA-256 is the evaluator hash ({path: sha256} maps)."""
    rows = []
    many = len(evidence.manifests) + len(json_manifests) > 1
    for rel in evidence.manifests:
        base = PurePosixPath(rel).parent
        entries, bad, absent = [], [], []
        for line in evidence.path(rel).read_text(errors='replace').splitlines():
            m = re.match(r'^([0-9a-f]{64}) [ *](.+)$', line.strip())
            if m:
                entries.append((m.group(1), m.group(2)))
        for want, path in entries:
            p = evidence.path((base / path).as_posix())
            if not inside(evidence.root, p) or not p.is_file():
                absent.append(path)
            elif sha256_path(p) != want:
                bad.append({'file': path, 'listed': want, 'committed': sha256_path(p)})
        matched = len(entries) - len(bad) - len(absent)
        label = f'judge manifest ({rel})' if many else 'judge manifest'
        if not entries:
            rows.append(row(label, NOT_FOUND, f'{rel} has no "<sha256>  <path>" lines', manifest=rel))
            continue
        summary = f'{matched}/{len(entries)} match' + (
            f'; differ: {", ".join(b["file"] for b in bad)}' if bad else '') + (
            f'; not committed: {", ".join(absent[:10])}' + (' …' if len(absent) > 10 else '') if absent else '')
        rows.append(row(label, PASS if matched == len(entries) else MISMATCH, summary, manifest=rel,
                        matched=matched, total=len(entries), differ=bad, not_committed=absent))
    for rel, root_rel in json_manifests:
        rows.append(json_manifest_row(evidence, rel, root_rel, f'judge manifest ({rel})' if many else
                                      'judge manifest'))
    if not rows:
        rows.append(row('judge manifest', NOT_FOUND, 'no judge.sha256 committed'))
    return rows


def json_manifest_row(evidence, rel, root_rel, label):
    """Each {path: sha256} map of the file, checked under the directory most of its paths exist in."""
    try:
        d = json.loads(evidence.path(rel).read_text())
    except (ValueError, UnicodeDecodeError):
        return row(label, NOT_FOUND, f'{rel} is not JSON', manifest=rel)
    maps = {k: v for k, v in (d.items() if isinstance(d, dict) else []) if isinstance(v, dict) and v
            and all(isinstance(x, str) and HEX64.fullmatch(x) for x in v.values())}
    if not maps:
        return row(label, NOT_FOUND, f'{rel} lists no {{path: sha256}} map', manifest=rel)
    dirs = sorted({'/'.join(PurePosixPath(f).parts[:i]) for f in evidence.files if is_under(f, root_rel)
                   for i in range(len(PurePosixPath(f).parts))} | {root_rel})
    parts, problems, details = [], [], {}
    for key, entries in maps.items():
        rels = [p for p in entries if inside(evidence.root, evidence.path(root_rel).joinpath(p))]

        def committed(b):
            # Checked again under each candidate directory, so the paths read stay in the records whatever the base.
            return [p for p in rels if inside(evidence.root, evidence.path(b).joinpath(p)) and evidence.path(b).joinpath(p).is_file()]

        def score(b):
            here = committed(b)
            return (sum(sha256_path(evidence.path(b).joinpath(p)) == entries[p] for p in here), len(here), -len(b))
        best = max(dirs, key=score)
        present = committed(best)
        if not present:
            parts.append(f'{key}: {len(entries)} not committed')
            details[key] = {'base': None, 'listed': len(entries), 'committed': 0}
            continue
        differ = [p for p in present if sha256_path(evidence.path(best).joinpath(p)) != entries[p]]
        absent = [p for p in entries if p not in present]
        parts.append(f'{key} (under {best or "."}): {len(present) - len(differ)}/{len(entries)} match'
                     + (f', {len(differ)} differ' if differ else '') + (f', {len(absent)} not committed'
                                                                        if absent else ''))
        details[key] = {'base': best or '.', 'listed': len(entries), 'differ': differ, 'not_committed': absent}
        if differ or absent:
            problems.append(key)
    return row(label, MISMATCH if problems else PASS, f'{rel} (its SHA-256 is the evaluator hash): '
               + '; '.join(parts), manifest=rel, maps=details)


# ---------------------------------------------------------------- source_digest

def tree_rules(info, repo_skip_sets):
    """(description, skip_anywhere, skip_top, skip_pyc, encoding) for the known tree_digest forms."""
    sets = sorted({frozenset(s) for s in info['skip_sets'] | repo_skip_sets} | {frozenset({'.git', '__pycache__'}),
                                                                                frozenset({'__pycache__'})},
                  key=lambda s: sorted(s))
    tops = [frozenset()] + sorted(info['top_skip_sets'], key=sorted)
    encodings = ['lines', 'json', 'raw', 'concat']
    calls = set(info['functions'].get('tree_digest', {}).get('calls', []))
    if 'read_bytes' in calls:
        encodings = ['raw']
    elif calls:
        encodings = ['lines', 'json', 'concat']
    rules = []
    for s in sets:
        for top in tops:
            for pyc in (False, True):
                for enc in encodings:
                    what = f'skip {"/".join(sorted(s))} anywhere' + (
                        f', {"/".join(sorted(top))} at the top' if top else '') + (', *.pyc' if pyc else '') + {
                        'lines': '; path NUL sha256 per file', 'json': '; sha256 of the sorted JSON {path: sha256}',
                        'raw': '; path + bytes', 'concat': '; path + sha256 per file, no separator'}[enc]
                    rules.append((what, s, top, pyc, enc))
    return rules


def tree_digests(git, commit, rules, targets, max_depth=3):
    """[(directory, rule description, value)] for every directory up to max_depth whose digest is in targets."""
    entries = git.entries(commit)
    dirs = {''}
    for path, _ in entries:
        parts = path.split('/')[:-1]
        for i in range(1, min(len(parts), max_depth) + 1):
            dirs.add('/'.join(parts[:i]))
    hits, seen = [], set()
    for d in sorted(dirs, key=lambda x: (x.count('/'), x)):
        prefix = d + '/' if d else ''
        files = [(path[len(prefix):], oid) for path, oid in entries if path.startswith(prefix)]
        for what, skip, top, pyc, enc in rules:
            sel = tuple(i for i, (rel, _) in enumerate(files)
                        if not (set(rel.split('/')) & skip or rel.split('/')[0] in top
                                or (pyc and rel.endswith('.pyc'))))
            key = (d, sel, enc)
            if key in seen or not sel:
                continue
            seen.add(key)
            h = hashlib.sha256()
            if enc == 'json':
                h.update(json.dumps({files[i][0]: git.digest(files[i][1]) for i in sel}, sort_keys=True).encode())
            else:
                for i in sel:
                    rel, oid = files[i]
                    if enc == 'lines':
                        h.update(rel.encode() + b'\0' + git.digest(oid).encode() + b'\n')
                    elif enc == 'concat':
                        h.update(rel.encode())
                        h.update(git.digest(oid).encode())
                    else:
                        h.update(rel.encode())
                        h.update(git.blob(oid))
            if h.hexdigest() in targets:
                hits.append((d or '.', what, h.hexdigest()))
    return hits


def where(commit, directory):
    return f'{commit[:7]}' + ('' if directory in ('', '.') else f':{directory}/')


def check_source_digest(git, evidence, check_rel, check, commit_arg, issue, repo_skip_sets):
    target, recorded_in = (check.get('source_digest') if check else None), check_rel
    quoted = [m for m in (issue or {}).get('source_digest_mentions', [])]
    if not (isinstance(target, str) and HEX64.fullmatch(target)):
        full = [m['prefix'] for m in quoted if len(m['prefix']) == 64]
        if not full:
            return row('source_digest', NOT_FOUND, 'the final check records no source_digest' if check else
                       'no check.json, and the issue quotes no full source_digest')
        target, recorded_in, quoted = full[0], 'the issue', []
    if git is None:
        return row('source_digest', NOT_AVAILABLE, 'the repository is not a git checkout; give a clone')
    problems = []
    if quoted and not any(mention_matches(m, target) for m in quoted):
        problems.append('the issue quotes ' + ', '.join(m['prefix'][:12] + '…' for m in quoted))
    roots = judge_roots(evidence)
    r = nearest_root(roots, check_rel) if check_rel else None
    py = []
    for root_rel in ([r] if r is not None else []) + [x for x in roots if x != r]:
        root = evidence.path(root_rel)
        py += _rglob(root / 'bench', '*.py', recursive=False) + _rglob(root, '*.py', recursive=False)
    rules = tree_rules(merge_python(sorted(set(py))), repo_skip_sets)
    named = commit_arg or (issue or {}).get('commit')
    details = {'recorded': target, 'recorded_in': recorded_in, 'rules_tried': len(rules)}
    tail = ('; ' + '; '.join(problems)) if problems else ''
    if named:
        commit = git.resolve(named)
        if not commit:
            return row('source_digest', MISMATCH, f'the named judged commit {named} is not in the repository',
                       **details)
        details['judged_commit'] = commit
        hits = tree_digests(git, commit, rules, {target})
        if hits:
            d, what, _ = hits[0]
            return row('source_digest', MISMATCH if problems else PASS, f'{target[:12]}… ({recorded_in}) reproduced '
                       f'from the tree of {where(commit, d)} ({what}){tail}', directory=d, rule=what, **details)
    commits = (git.run('rev-list', '--all', f'--max-count={MAX_SEARCH_COMMITS}') or '').split()
    found = []
    for c in commits:
        if c == details.get('judged_commit'):
            continue
        found = [{'commit': c, 'directory': d, 'rule': what} for d, what, _ in tree_digests(git, c, rules, {target})]
        if found:
            break
    details['searched_commits'] = len(commits)
    if named:
        if found:
            f = found[0]
            return row('source_digest', MISMATCH, f'the tree of {named} does not reproduce {target[:12]}… '
                       f'({recorded_in}); the tree of {where(f["commit"], f["directory"])} does{tail}', found=found,
                       **details)
        return row('source_digest', MISMATCH, f'the tree of {named} does not reproduce {target[:12]}… ({recorded_in}; '
                   f'any directory up to three levels, every known form), nor does any other commit{tail}', **details)
    if found:
        f = found[0]
        return row('source_digest', MISMATCH if problems else PASS, f'{target[:12]}… ({recorded_in}) reproduced from '
                   f'the tree of {where(f["commit"], f["directory"])} ({f["rule"]}); the issue names no judged '
                   f'commit{tail}', found=found, **details)
    return row('source_digest', NOT_FOUND, f'no committed tree reproduces {target[:12]}… ({recorded_in}; '
               f'{len(commits)} commits, directories up to three levels, every known form): the judged tree is not '
               f'in the repository as committed (e.g. it was built from upstream plus a patch){tail}', **details)


# ---------------------------------------------------------------- the final check and the speedup

def check_final(evidence, check_rel, check):
    if check is None:
        return row('final check', NOT_FOUND, 'no check.json-like file (status + evaluator_sha256) committed')
    problems = []
    if check.get('status') != 'PASS':
        problems.append(f'status {check.get("status")}')
    if check.get('final') is not True:
        problems.append('not a final check (final is ' + json.dumps(check.get('final')) + ')')
    for flag in ('quick', 'n1', 'skip_timing'):
        if check.get(flag) is True:
            problems.append(f'{flag} is true')
    correctness = check.get('correctness') if isinstance(check.get('correctness'), dict) else {}
    tier = correctness.get('measured_tier')
    if tier in TIERS and TIERS.index(tier) > TIERS.index('N2'):
        problems.append(f'tier {tier} is above N2')
    others = [rel for rel, d in evidence.checks if rel != check_rel and d.get('final') is True]
    absent = [f for f in ('quick', 'n1', 'skip_timing') if f not in check]
    facts = f'{check_rel}: status {check.get("status")}, final {json.dumps(check.get("final"))}' + (
        f', tier {tier}' if tier else '') + (f', speedup {speedup_of(check)}' if speedup_of(check) else '')
    return row('final check', MISMATCH if problems else PASS, facts + ('; ' + '; '.join(problems) if problems else ''),
               check=check_rel, status_field=check.get('status'), final=check.get('final'), tier=tier,
               flags_absent=absent, other_final_checks=others)


def check_speedup(check_rel, check, issue):
    s = speedup_of(check) if check else None
    if s is None:
        return row('speedup', NOT_FOUND, 'the final check has no performance.speedup' if check else 'no check.json')
    if not issue or not issue['speedups']:
        return row('speedup', NOT_FOUND, f'check.json {s}; no speedup in an issue body to compare', check=s)
    reported = issue['speedups']
    hits = speedup_matches(s, reported)
    head = reported[0]['text'] + '×'
    if hits:
        note = '' if hits[0] is reported[0] else f' (the field leads with {head})'
        return row('speedup', PASS, f'check.json {s} = reported {hits[0]["text"]}×{note}', check=s,
                   reported=[r['text'] for r in reported])
    return row('speedup', MISMATCH, f'check.json {s} matches none of the reported ' +
               ', '.join(r['text'] + '×' for r in reported), check=s, reported=[r['text'] for r in reported])


# ---------------------------------------------------------------- trajectories (this repository's numerics)

def load_trajectory_module():
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from numerics import trajectory
        return trajectory, None
    except Exception as exc:  # the rows say why, instead of the run failing
        return None, f'{type(exc).__name__}: {exc}'
    finally:
        sys.path.remove(str(REPO_ROOT))


def close(a, b, rel=1e-9):
    if a is None or b is None:
        return a is b
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b)) or (math.isnan(a) and math.isnan(b))


def choose_frozen(evidence, check_rel):
    if not evidence.frozen:
        return None, None
    roots = judge_roots(evidence)
    r = nearest_root(roots, check_rel) if check_rel else None
    under = [(rel, d) for rel, d in evidence.frozen if r is not None and is_under(rel, r)]
    return (under or evidence.frozen)[0]


def reference_dirs(traj, evidence, frozen):
    """Trajectory directories whose endpoint values reproduce the frozen reference values on every frozen seed."""
    want = {int(s): v for s, v in frozen['reference_values'].items()}
    out = []
    for d in sorted(evidence.traj_dirs):
        try:
            runs = traj.load_runs(evidence.path(d))
            values = {seed: traj.endpoint_values(run, frozen['spec']) for seed, run in runs.items()}
        except (KeyError, ValueError, TypeError):
            continue
        if set(values) == set(want) and all(close(values[s][n], want[s][n]) for s in want for n in want[s]):
            out.append(d)
    return out


def trajectory_rows(evidence, check_rel, check, args):
    traj, error = load_trajectory_module()
    tier = ((check or {}).get('correctness') or {}).get('measured_tier') if isinstance(
        (check or {}).get('correctness'), dict) else None
    frozen_rel, frozen = choose_frozen(evidence, check_rel)
    rows = []
    others = ', '.join(f'{k} ({len(v)} files)' for k, v in evidence.other_traj_schemas.items())
    if traj is None:
        msg = f'this repository\'s numerics.trajectory could not be loaded ({error})'
        return [row(c, NOT_AVAILABLE, msg) for c in ('gate 3', 'trajectory sigma', 'calibration')]
    if frozen is None and evidence.specs and evidence.traj_dirs:
        # a spec and reference recordings, but no frozen file: freeze the reference recordings like the formulation
        spec_rel, spec = evidence.specs[0]
        for d in sorted(evidence.traj_dirs):
            try:
                frozen = traj.freeze(evidence.path(d), spec)
                frozen_rel = f'{spec_rel} + {d} (frozen here)'
                break
            except (KeyError, ValueError, TypeError):
                continue
    if frozen is None:
        if tier == 'N0':
            msg = 'the final check is bitwise (N0): gate 3 did not run'
            return [row(c, NOT_APPLICABLE, msg) for c in ('gate 3', 'trajectory sigma', 'calibration')]
        msg = 'no numerics-trajectory-frozen@2 file (or spec plus reference recordings) committed' + (
            f'; trajectory records in another schema: {others}, which this repository\'s numerics does not read'
            if others else '')
        return [row(c, NOT_FOUND, msg) for c in ('gate 3', 'trajectory sigma', 'calibration')]
    refs = reference_dirs(traj, evidence, frozen)
    check_dir = PurePosixPath(check_rel).parent.as_posix() if check_rel else None
    cand_dirs = [d for d in sorted(evidence.traj_dirs) if check_dir is not None and is_under(d, check_dir)
                 and d not in refs]
    rows.append(gate3_row(traj, evidence, frozen_rel, frozen, check_rel, check, check_dir, cand_dirs, refs, tier))
    rows.append(sigma_row(traj, evidence, frozen_rel, frozen, refs))
    rows.append(calibration_row(traj, evidence, frozen_rel, frozen, refs, cand_dirs, args))
    return rows


def gate3_row(traj, evidence, frozen_rel, frozen, check_rel, check, check_dir, cand_dirs, refs, tier):
    base = {'frozen': frozen_rel}
    if tier == 'N0':
        return row('gate 3', NOT_APPLICABLE, 'the final check is bitwise (N0): gate 3 did not run', **base)
    if not cand_dirs:
        unclassified = [d for d in sorted(evidence.traj_dirs) if d not in refs]
        return row('gate 3', NOT_FOUND, f'no numerics-trajectory@1 recording under {check_dir or "the final check"}'
                   ' (the candidate trajectory of the final check is not committed)', reference_recordings=refs,
                   other_recordings=unclassified, **base)
    committed = []
    correctness = (check or {}).get('correctness') if isinstance((check or {}).get('correctness'), dict) else {}
    if isinstance(correctness.get('trajectory'), dict) and isinstance(correctness['trajectory'].get('endpoints'),
                                                                      dict):
        committed.append((f'{check_rel} correctness.trajectory', correctness['trajectory']))
    committed += [(rel, d) for rel, d in evidence.reports if is_under(rel, check_dir)]
    k = next((d.get('sigma_k') for _, d in committed if isinstance(d.get('sigma_k'), (int, float))), 3.0)
    cand = cand_dirs[0]
    try:
        rep = traj.bound(frozen, evidence.path(cand), k=k)
    except (KeyError, ValueError, TypeError) as exc:
        return row('gate 3', MISMATCH, f'bound() fails on {cand}: {exc}', candidate=cand, **base)
    sig = [abs(e['mean_in_sigma']) for e in rep['endpoints'].values() if e.get('mean_in_sigma') is not None]
    spread = f'{min(sig):.2f}–{max(sig):.2f}σ' if sig else 'no σ'
    summary = (f'recomputed on {cand} (seeds {rep["seeds"]}, {len(rep["endpoints"])} endpoints, k={k:g}): '
               f'{rep["verdict"]}, |bias| {spread}')
    base.update(candidate=cand, recomputed={'verdict': rep['verdict'], 'seeds': rep['seeds'],
                                            'endpoints': {n: {'state': e['state'], 'mean_in_sigma': e['mean_in_sigma']}
                                                          for n, e in rep['endpoints'].items()}})
    if rep['verdict'] == 'error':
        return row('gate 3', MISMATCH, summary + f': {rep.get("error")}', **base)
    if not committed:
        return row('gate 3', NOT_FOUND, summary + '; no committed trajectory report to compare it with', **base)
    problems = []
    for rel, d in committed:
        if d.get('verdict') != rep['verdict']:
            problems.append(f'{rel}: verdict {d.get("verdict")}')
        if set(d['endpoints']) != set(rep['endpoints']):
            problems.append(f'{rel}: endpoints {sorted(d["endpoints"])}')
            continue
        for n, e in rep['endpoints'].items():
            c = d['endpoints'][n]
            if c.get('state') != e['state'] or not close(c.get('mean'), e['mean']) \
                    or not close(c.get('sigma_seed'), e['sigma_seed']):
                problems.append(f'{rel}: {n} {c.get("state")} {c.get("mean_in_sigma")}σ, recomputed {e["state"]} '
                                f'{e["mean_in_sigma"]}σ')
    base['compared_with'] = [rel for rel, _ in committed]
    if problems:
        return row('gate 3', MISMATCH, summary + '; differs from ' + '; '.join(problems[:4]), problems=problems,
                   **base)
    return row('gate 3', PASS, summary + '; equals ' + ', '.join(rel for rel, _ in committed), **base)


def sigma_row(traj, evidence, frozen_rel, frozen, refs):
    if ' (frozen here)' in str(frozen_rel):
        return row('trajectory sigma', NOT_APPLICABLE, f'σ was frozen here from {frozen_rel}', frozen=frozen_rel)
    if not refs:
        return row('trajectory sigma', NOT_FOUND, ('no committed recordings reproduce the frozen reference values on '
                   f'seeds {frozen.get("reference_seeds")}') if evidence.traj_dirs else
                   'no numerics-trajectory@1 recordings committed', frozen=frozen_rel,
                   recordings=sorted(evidence.traj_dirs))
    d = refs[0]
    again = traj.freeze(evidence.path(d), frozen['spec'], k=frozen.get('k', 2.0))
    bad = [n for n, e in frozen['endpoints'].items()
           if n not in again['endpoints'] or not close(e.get('sigma_seed'), again['endpoints'][n]['sigma_seed'])
           or not close(e.get('reference_mean'), again['endpoints'][n]['reference_mean'])]
    summary = f'σ of {len(frozen["endpoints"])} endpoints recomputed from {d} (seeds {again["reference_seeds"]})'
    summary += f'; differs: {", ".join(bad)}' if bad else f'; equals {frozen_rel}'
    return row('trajectory sigma', MISMATCH if bad else PASS, summary, frozen=frozen_rel, recordings=d, differ=bad)


def match_dir(evidence, recorded):
    """A trajectory directory of the records whose trailing path components equal those of a recorded root."""
    parts = [p for p in PurePosixPath(str(recorded)).parts if p not in ('/', '.')]
    best, depth = [], 0
    for d in evidence.traj_dirs:
        dp = PurePosixPath(d).parts
        n = 0
        while n < min(len(dp), len(parts)) and dp[-1 - n] == parts[-1 - n]:
            n += 1
        if n and n > depth:
            best, depth = [d], n
        elif n and n == depth:
            best.append(d)
    return best[0] if len(best) == 1 else None


def calibration_row(traj, evidence, frozen_rel, frozen, refs, cand_dirs, args):
    if not hasattr(traj, 'leave_one_out'):
        return row('calibration', NOT_AVAILABLE, 'this repository\'s numerics has no trajectory leave-one-out '
                   '(numerics.trajectory.leave_one_out)', frozen=frozen_rel)
    variants, controls, declared_by, unresolved = list(args.traj_variant or []), list(args.traj_control or []), [], []
    if variants or controls:
        declared_by.append('command line')
    for rel, rep in evidence.loo_reports:
        for run in rep.get('runs', []):
            d = match_dir(evidence, run.get('root', ''))
            if d is None:
                unresolved.append(str(run.get('root')))
            elif run.get('kind') == 'variant' and d not in variants:
                variants.append(d)
            elif run.get('kind') == 'control' and d not in controls:
                controls.append(d)
        declared_by.append(rel)
    unclassified = [d for d in sorted(evidence.traj_dirs) if d not in refs + cand_dirs + variants + controls]
    base = {'frozen': frozen_rel, 'variants': variants, 'controls': controls, 'declared_by': declared_by,
            'unclassified_recordings': unclassified, 'unresolved_roots': unresolved}
    if not variants or not controls:
        missing = ' and '.join(x for x, v in (('variant', variants), ('control', controls)) if not v)
        return row('calibration', NOT_FOUND, f'no {missing} trajectories declared (a committed numerics traj-loo '
                   'report, or --traj-variant / --traj-control)' + (
                       f'; recordings not classified: {", ".join(unclassified)}' if unclassified else ''), **base)
    for d in variants + controls:
        if not evidence.path(d).is_dir():
            return row('calibration', NOT_FOUND, f'{d} is not a directory of the records', **base)
    res = traj.leave_one_out(frozen, [evidence.path(d) for d in variants], [evidence.path(d) for d in controls],
                             k=3.0)
    prefix = str(evidence.root) + os.sep
    res['problems'] = [str(p).replace(prefix, '') for p in res.get('problems', [])]
    base.update(variant_rejections=res.get('variant_rejections'), control_passes=res.get('control_passes'),
                problems=res['problems'][:10])
    summary = (f'leave_one_out: variants rejected in {res.get("variant_rejections")}, controls passed in '
               f'{res.get("control_passes")} (gate seed {res.get("gate_seed")})')
    committed = [rel for rel, rep in evidence.loo_reports if rep.get('ok') is not res.get('ok')]
    if committed:
        summary += f'; the committed report {committed[0]} says ok={not res.get("ok")}'
    return row('calibration', PASS if res.get('ok') and not committed else MISMATCH,
               summary + ('' if res.get('ok') else '; ' + '; '.join(res.get('problems', [])[:2])), **base)


# ---------------------------------------------------------------- agent trace & WORK_LOG

def _session_record_engine(rec):
    if not isinstance(rec, dict):
        return None
    rtype = rec.get('type')
    if rtype in ('session_meta', 'response_item', 'event_msg', 'turn_context'):
        return 'codex'
    if 'sessionId' in rec or (rtype in ('user', 'assistant', 'system', 'progress') and isinstance(rec.get('message'), dict)):
        return 'claude'
    if ('stepIndex' in rec or isinstance(rec.get('tool_calls'), list)
            or (rec.get('role') in ('model', 'assistant', 'user')
                and bool(set(rec) & {'content', 'parts', 'text', 'tool_calls', 'usage'}))):
        return 'agy'
    return None


def inspect_session_jsonl(path):
    """Return {'engine', 'records', 'agent_records', 'bytes'} if path is a valid agent session JSONL(.gz), else None."""
    opener = gzip.open if path.name.lower().endswith('.gz') else open
    records, agent_records, engine = 0, 0, None
    try:
        with opener(path, 'rt', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records += 1
                if records <= 200 or agent_records == 0:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    eng = _session_record_engine(rec)
                    if eng:
                        agent_records += 1
                        if engine is None:
                            engine = eng
    except (OSError, EOFError, ValueError):
        return None
    if agent_records == 0:
        return None
    return {'engine': engine, 'records': records, 'agent_records': agent_records, 'bytes': path.stat().st_size}


def check_agent_trace(evidence):
    """Verify both WORK_LOG.md and at least one valid raw agent session JSONL(.gz) are committed."""
    work_logs = [rel for rel in evidence.work_logs if evidence.path(rel).stat().st_size > 0]
    valid_sessions, ignored_jsonl = [], []
    for rel in evidence.session_candidates:
        info = inspect_session_jsonl(evidence.path(rel))
        if info:
            valid_sessions.append(dict(info, file=rel))
        else:
            ignored_jsonl.append(rel)
    trace_jsons = [rel for rel, _ in evidence.trace_jsons]
    details = {
        'work_logs': work_logs,
        'sessions': valid_sessions,
        'ignored_non_session_jsonl': ignored_jsonl,
        'trace_summaries': evidence.trace_summaries,
        'trace_jsons': trace_jsons,
        'supervisors': evidence.supervisors,
    }
    extras = []
    if trace_jsons:
        extras.append(trace_jsons[0])
    if evidence.supervisors:
        extras.append(evidence.supervisors[0])
    extra_note = (f'; also found {", ".join(extras)}' if extras else '')

    if work_logs and valid_sessions:
        s0 = valid_sessions[0]
        sess_desc = (f'{len(valid_sessions)} session file(s), e.g. {s0["file"]} '
                     f'({s0["engine"]}, {s0["records"]} records, {s0["bytes"] / 1024:.1f} KiB)')
        return row('agent trace', PASS, f'{work_logs[0]} + {sess_desc}{extra_note}', **details)
    if work_logs and not valid_sessions:
        summary_only = ', '.join(evidence.trace_summaries + trace_jsons)
        hint = f' (summary only: {summary_only})' if summary_only else ''
        return row('agent trace', MISMATCH,
                   f'{work_logs[0]} found{hint}, but no raw agent session trace (*.jsonl / *.jsonl.gz) committed; '
                   'export with goal/export_case_trace.sh <task>', **details)
    if valid_sessions and not work_logs:
        s0 = valid_sessions[0]
        return row('agent trace', MISMATCH,
                   f'session trace {s0["file"]} ({s0["engine"]}, {s0["records"]} records) found, '
                   'but WORK_LOG.md is missing', **details)
    if evidence.trace_summaries or trace_jsons:
        found = ', '.join(evidence.trace_summaries + trace_jsons)
        return row('agent trace', MISMATCH,
                   f'only summary artifact(s) found ({found}); both WORK_LOG.md and raw session trace '
                   '(*.jsonl / *.jsonl.gz) are missing', **details)
    return row('agent trace', NOT_FOUND,
               'no WORK_LOG.md or agent session trace (*.jsonl / *.jsonl.gz) committed; '
               'export with goal/export_case_trace.sh <task>', **details)


# ---------------------------------------------------------------- output

def cell(text, limit=700):
    text = ' '.join(str(text).split())
    if len(text) > limit:
        text = text[:limit - 1] + '…'
    text = text.replace('\\', '\\\\').replace('|', '\\|').replace('<', '&lt;').replace('>', '&gt;').replace('`', '\\`')
    return re.sub(r'(^|[^A-Za-z0-9_.-])@', r'\1@&#8203;', text)       # no @mentions from the records


def markdown(report):
    lines = ['### Automatic case check', '']
    src = report['repository']
    at = f' at `{cell(report["evidence_ref"])}`'
    if report['evidence_commit']:
        at += f' (`{report["evidence_commit"][:12]}`)'
    judged = (f'judged commit `{cell(report["judged_commit"])}`' if report.get('judged_commit') else
              'no judged commit named')
    lines.append(f'Records read from {cell(src)}{at}; {judged}.')
    if report.get('note'):
        lines.append(f'{cell(report["note"])}.')
    lines += ['', '| Check | Result | Found |', '|---|---|---|']
    for r in report['rows']:
        lines.append(f'| {cell(r["check"], 80)} | **{r["status"]}** | {cell(r["summary"])} |')
    counts = ', '.join(f'{n} {s}' for s, n in report['counts'].items() if n)
    lines += ['', f'{counts}. This check reads the records the repository commits; it does not rerun the judge. '
              'NOT FOUND: the repository has nothing to check; NOT AVAILABLE: this check cannot compute it. '
              'Details per row are in the JSON report of the workflow run.']
    return '\n'.join(lines) + '\n'


def load_fast_sandbox_module():
    inserted = False
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
        inserted = True
    try:
        from goal import sandbox as goal_sandbox
        return goal_sandbox
    except Exception:
        return None
    finally:
        if inserted and str(REPO_ROOT) in sys.path:
            sys.path.remove(str(REPO_ROOT))


def verify(path, scratch, issue, args):
    git = Git(path) if Git(path).resolve('HEAD') else None
    note = None
    is_final = bool(getattr(args, 'final', False) or os.environ.get('RBA_FINAL_COLD') == '1')
    use_fast_cow = bool(getattr(args, 'fast_cow', False) and not is_final)
    fsbx = load_fast_sandbox_module() if (is_final or use_fast_cow or getattr(args, 'compile_cache_dir', None)) else None
    if is_final and fsbx is not None:
        fsbx.WarmProbeDaemon.stop_all()
    elif not is_final and getattr(args, 'compile_cache_dir', None) and fsbx is not None:
        fsbx.configure_compile_cache_env(args.compile_cache_dir)

    if git is not None:
        ref, commit, note = choose_evidence_ref(git, args.evidence_ref)
        if use_fast_cow and fsbx is not None:
            ro_base, _ = fsbx.default_cache().ensure_ro_commit(path, commit)
            fsbx.hardlink_or_copy_tree(ro_base, scratch, skip_names=('.git',), skip_globs=())
            records = Path(scratch)
        else:
            records = git.materialize(commit, scratch)
    else:
        ref, commit, records = '(working directory)', '', path
    try:
        evidence = Evidence(records)
        check_rel, check = choose_check(evidence, issue, args.check)
        known, repo_skip_sets = known_definitions()
        evaluator_rows, json_manifests = check_evaluator(evidence, check_rel, check, issue, known)
        rows = check_manifests(evidence, json_manifests) + evaluator_rows
        rows.append(check_source_digest(git, evidence, check_rel, check, args.commit, issue, repo_skip_sets))
        rows.append(check_final(evidence, check_rel, check))
        rows.append(check_speedup(check_rel, check, issue))
        rows += trajectory_rows(evidence, check_rel, check, args)
        rows.append(check_agent_trace(evidence))
    finally:
        if git is not None:
            git.close()
    return ref, commit, check_rel, note, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--repo', help='https://github.com/<owner>/<repo>, or a local git checkout')
    ap.add_argument('--commit', help='the judged commit (default: the issue\'s "Judged commit")')
    ap.add_argument('--evidence-ref', help='branch or commit holding the records (default: the default branch)')
    ap.add_argument('--issue-body', help='the case issue\'s Markdown body')
    ap.add_argument('--check', help='path of the final check.json in the records (default: chosen automatically)')
    ap.add_argument('--traj-variant', action='append', help='trajectory directory of a legitimate variant')
    ap.add_argument('--traj-control', action='append', help='trajectory directory of a control arm')
    ap.add_argument('--workdir', help='where to clone (default: a temporary directory)')
    ap.add_argument('--final', action='store_true',
                    help='official cold verification (default behavior; disables --fast-cow and --compile-cache-dir)')
    ap.add_argument('--fast-cow', action='store_true',
                    help='inner-loop acceleration: cache git commit in SparseCOWCache and overlay via O(1) hardlinks')
    ap.add_argument('--compile-cache-dir',
                    help='inner-loop acceleration: configure persistent NVMe compile cache directory')
    ap.add_argument('--out-json', default='case-verify.json')
    ap.add_argument('--out-md', default='case-verify.md')
    args = ap.parse_args(argv)
    issue = parse_issue(Path(args.issue_body).read_text()) if args.issue_body else None
    repo = args.repo or (issue or {}).get('repository')
    if not repo and not issue:
        ap.error('give --repo, or an --issue-body whose "Optimized repository" is a GitHub URL')
    ref, commit, check_rel, note = '-', '', None, None
    if not repo:
        rows = [row('repository', NOT_FOUND, 'the issue\'s "Optimized repository" field holds no GitHub URL')]
    else:
        with tempfile.TemporaryDirectory(prefix='case-verify-', dir=args.workdir) as tmp:
            try:
                path = Path(repo) if Path(repo).is_dir() else clone(repo, Path(tmp, 'repo'))
            except (RuntimeError, subprocess.TimeoutExpired, SystemExit) as exc:
                reason = exc.args[0] if exc.args else exc
                reason = reason[0] if isinstance(reason, list) else reason
                path, rows = None, [row('repository', NOT_FOUND, f'{repo} could not be cloned: {reason}')]
            if path is not None:
                ref, commit, check_rel, note, rows = verify(path, Path(tmp, 'records'), issue, args)
    report = {'schema': SCHEMA, 'repository': repo, 'evidence_ref': ref, 'evidence_commit': commit,
              'judged_commit': args.commit or (issue or {}).get('commit'), 'final_check': check_rel, 'note': note,
              'issue': issue, 'counts': {s: sum(r['status'] == s for r in rows) for s in STATUSES}, 'rows': rows}
    Path(args.out_json).write_text(json.dumps(report, indent=1, default=str) + '\n')
    Path(args.out_md).write_text(markdown(report))
    print(markdown(report))
    return 0


if __name__ == '__main__':
    sys.exit(main())
