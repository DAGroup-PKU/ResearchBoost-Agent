"""Leak guard: nothing from earlier optimization work may reach the agent.

Scans agent-visible material for banned content: results and targets from earlier runs, run names, references to
optimized solutions, work logs, notes, profiles and hotspot analyses, methodology prompts (skills), earlier
hardware, and task narratives inside the workspace (the task statement is instruction.md).

Agent-visible material of a task (agent_visible_files):
  - instruction.md (the task statement Harbor gives the agent);
  - everything the image recipe copies in (the COPY sources of environment/Dockerfile: the judge workspace, the
    startup code, the constraints file);
  - the task's preparation packs (prep-pack/), mounted read-only into the container.

The bench's agent harness (agents/rba_harness.py, harness=rba) is agent-visible too: its process addendum (rendered
for every task given) and its continuation message, and the skill cards in agents/rba_skills/, which the agent
wrappers copy into the container. It is deliberate methodology, so the methodology tokens (work log, hotspots, skill
names, wrap-up) are allowed there; everything else applies, and the skill cards must not name a bench task or its
models (answer leakage about these exact tasks).

With --image, a built image is scanned as well: /opt/researchboost without the upstream reference checkout
(ws/targets) and /home/agent, copied out of a created (never started) container. The candidate tree must be the
clean upstream checkout: /submission/<task> at bench.json's reference_commit with no changes.

    python scripts/leak_guard.py tasks/llava tasks/yoco tasks/nanochat tasks/bagel_sft
    python scripts/leak_guard.py tasks/llava --image llava=<image tag>     # needs docker
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents import rba_harness  # noqa: E402

# Applied to every text file.
TOKENS = [
    (r'(?i)\bfaster-[a-z]', 'reference to an optimized solution repository (Faster-*)'),
    (r'WORK_LOG', 'work log'),
    (r'NOTES\.md', 'notes file'),
    (r'(?i)hot-?spots?', 'hotspot analysis'),
    (r'baseline\.md', 'baseline profile document'),
    (r'\.codex/skills', 'methodology skills from earlier goal runs'),
    (r'(?i)\btrain-opt-[a-z-]+', 'methodology skill name'),
    (r'(?i)sglang-diffusion-(benchmark|performance)', 'methodology skill name'),
    (r'(?<![A-Z0-9])H20s?\b', 'earlier hardware (timings and profiles from H20 runs)'),
    (r'(?i)\bResearchBoost-Agent\b', 'the earlier optimization harness'),
    (r'(?i)\bgoal run\b|\bwrap[ -]up\b', 'methodology or wrap-up instructions'),
    (r'(?i)\bjudge[_ ]changes\b', 'judge change log'),
    # run and commit names of earlier optimization runs
    (r'\b(r58|r69|packed17|sf_opt|stack020|final6|cc-opt|R08|R18)\b', 'run name of an earlier optimization run'),
    (r'\b(e61a2e0|8254cb6|19b7549|c857982|dca857f)\b', 'commit of an earlier optimization run'),
]
# Reasons above that the harness layer (process addendum, skill cards) may contain: it is the sanctioned methodology.
HARNESS_ALLOWED = {'work log', 'hotspot analysis', 'methodology skill name', 'methodology or wrap-up instructions'}
# Applied to the skill cards: a card that names a bench task or its models carries answers about it.
SKILL_TOKENS = [
    (r'(?i)\b(llava|vicuna|yoco|nanochat|climbmix|bagel|bagel_sft|slime_grpo|slime_opd|gaussian[-_ ]splatting)\b',
     'a bench task or its model named in a skill card'),
    (r'(?<![A-Z0-9])(H200|H100|H20)\b', 'specific hardware named in a skill card'),
]
# Applied to narrative and code (not to package lists or recorded run data, where any number can occur).
NUMBERS = [
    (r'(?i)(speed-?up|faster|target)[^\n.(]{0,30}?\b\d+(\.\d+)?\s*[x×](?![\w(])', 'speedup target or result'),
    (r'(?i)\b\d+(\.\d+)?\s*[x×]\s*(speed-?up|faster)', 'speedup target or result'),
    (r'(?i)speed-?up[^\n]{0,20}?(≥|>=|>)\s*\d', 'speedup target'),
    (r'\b(2\.0297|1\.7218|1\.5618|1\.859|2\.60|2\.27|5\.32|5\.26|4\.38|2\.08|2\.03|1\.72|1\.86|3\.46)\b',
     'speedup measured in an earlier optimization run'),
    (r'\b3\.73 s\b|\b69\.6 GiB\b|\b37\.3 s\b', 'reference timing from earlier hardware'),
]
NARRATIVE_SUFFIXES = {'.md', '.py', '.toml', '.sh', '.yaml', '.yml', '.cfg', '.ini', ''}
# Files that must not exist in agent-visible material.
BANNED_NAMES = [
    (r'(^|/)GOAL\.md$', 'task narrative inside the workspace (the task statement is instruction.md)'),
    (r'(^|/)(WORK_LOG|NOTES|baseline|judge_changes)\.md$', 'work log, notes, baseline profile or judge change log'),
    (r'(^|/)profile\.(json|md)$|\.torchprof\.json$|\.trace\.json$|\.nsys-rep$|\.qdrep$|\.ncu-rep$', 'profile output'),
]
BINARY_SUFFIXES = {'.pt', '.pth', '.bin', '.safetensors', '.mdb', '.npy', '.npz', '.pkl', '.so', '.pyc', '.png',
                   '.whl', '.jpg', '.jpeg', '.gz', '.tgz', '.zip'}


def _text(path):
    if path.suffix.lower() in BINARY_SUFFIXES:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b'\0' in data[:4096]:
        return None
    return data.decode('utf-8', errors='replace')


def scan_text(label, text, numbers=True):
    findings = []
    for pattern, reason in TOKENS + (NUMBERS if numbers else []):
        for match in re.finditer(pattern, text):
            line = text.count('\n', 0, match.start()) + 1
            findings.append({'file': label, 'line': line, 'match': match.group(0)[:80], 'reason': reason})
    return findings


def scan_file(path, label):
    findings = []
    for pattern, reason in BANNED_NAMES:
        if re.search(pattern, label):
            findings.append({'file': label, 'line': 0, 'match': Path(label).name, 'reason': reason})
    text = _text(path)
    if text is None:
        return findings
    numbers = path.suffix in NARRATIVE_SUFFIXES or path.name == 'bench.json'
    return findings + scan_text(label, text, numbers)


def dockerfile_sources(environment):
    """COPY/ADD sources of environment/Dockerfile (relative to the build context)."""
    sources = []
    for line in (environment / 'Dockerfile').read_text().replace('\\\n', ' ').splitlines():
        words = shlex.split(line, comments=True) if line.strip() else []
        if words and words[0].upper() in ('COPY', 'ADD'):
            args = [w for w in words[1:] if not w.startswith('--')]
            sources += args[:-1]
    return sources


def agent_visible_files(task):
    """(path, label) of every file of a task that the agent can see."""
    task = Path(task)
    out = [(task / 'instruction.md', 'instruction.md')]
    environment = task / 'environment'
    for source in dockerfile_sources(environment):
        root = environment / source
        files = [root] if root.is_file() else sorted(p for p in root.rglob('*') if p.is_file())
        for path in files:
            if '__pycache__' in path.parts:
                continue
            out.append((path, path.relative_to(task).as_posix()))
    # Preparation packs are mounted read-only into the container (/opt/researchboost/prep-pack).
    packs = task / 'prep-pack'
    if packs.is_dir():
        out += [(path, path.relative_to(task).as_posix()) for path in sorted(packs.rglob('*')) if path.is_file()]
    return out


def scan_task(task):
    findings = []
    for path, label in agent_visible_files(task):
        findings += scan_file(path, label)
    return findings


def scan_tree(root, skip=()):
    """Every file under root (an extracted image directory), except the relative paths in skip."""
    root = Path(root)
    findings = []
    for path in sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink()):
        label = path.relative_to(root).as_posix()
        if '__pycache__' in path.parts or any(label == s or label.startswith(s + '/') for s in skip):
            continue
        findings += scan_file(path, label)
    return findings


def scan_image(tag, task):
    """Copy the agent-visible directories out of a created (not started) container of the image and scan them;
    check that the candidate tree is the clean upstream checkout."""
    task = Path(task)
    config = json.loads((task / 'environment/workspace/bench/bench.json').read_text())
    reference = config['reference']                       # relative to the workspace (str or multi-repo dict)
    name = task.name
    sub_name = 'gaussian-splatting' if name == 'gaussian_splatting' else name
    ref_skips = (
        tuple('ws/' + v for v in reference.values() if isinstance(v, str))
        if isinstance(reference, dict)
        else ('ws/' + reference,)
    )
    cid = subprocess.run(['docker', 'create', tag], check=True, capture_output=True, text=True).stdout.strip()
    findings = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for src in ('/opt/researchboost', '/home/agent', '/submission/%s' % sub_name):
                dest = Path(tmp) / src.strip('/').replace('/', '_')
                subprocess.run(['docker', 'cp', '%s:%s' % (cid, src), str(dest)], check=True, capture_output=True)
            findings += [dict(f, file='/opt/researchboost/' + f['file'])
                         for f in scan_tree(Path(tmp) / 'opt_researchboost', skip=ref_skips)]
            findings += [dict(f, file='/home/agent/' + f['file']) for f in scan_tree(Path(tmp) / 'home_agent')]
            tree = Path(tmp) / ('submission_' + sub_name)
            ws_root = Path(tmp) / 'opt_researchboost' / 'ws'
            ref_commit = config.get('reference_commit')
            ref_file = ws_root / 'task' / 'reference_commit'
            if not ref_commit and ref_file.is_file():
                ref_commit = ref_file.read_text().strip()
            if isinstance(reference, dict) and isinstance(config.get('candidate'), dict):
                for key, cand_rel in sorted(config['candidate'].items()):
                    cand_repo = tree / cand_rel
                    ref_rel = reference.get(key)
                    ref_repo = (ws_root / ref_rel) if isinstance(ref_rel, str) else None
                    head = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(cand_repo), 'rev-parse', 'HEAD'],
                                          capture_output=True, text=True).stdout.strip()
                    dirty = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(cand_repo), 'status', '--porcelain'],
                                           capture_output=True, text=True).stdout.strip()
                    want_head = ref_commit if key == 'slime' and ref_commit else (
                        subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(ref_repo), 'rev-parse', 'HEAD'],
                                       capture_output=True, text=True).stdout.strip()
                        if ref_repo and (ref_repo / '.git').exists() else ''
                    )
                    if not head or (want_head and head != want_head) or dirty:
                        findings.append({'file': '/submission/%s/%s' % (sub_name, cand_rel), 'line': 0,
                                         'match': head[:12],
                                         'reason': 'the candidate tree is not the clean upstream checkout at %s%s'
                                                   % ((want_head or head)[:12], ' (changed files)' if dirty else '')})
            else:
                head = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(tree), 'rev-parse', 'HEAD'],
                                      capture_output=True, text=True).stdout.strip()
                dirty = subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(tree), 'status', '--porcelain'],
                                       capture_output=True, text=True).stdout.strip()
                if not head or (ref_commit and head != ref_commit) or dirty:
                    findings.append({'file': '/submission/' + sub_name, 'line': 0, 'match': head[:12],
                                     'reason': 'the candidate tree is not the clean upstream checkout at %s%s'
                                               % ((ref_commit or head)[:12], ' (changed files)' if dirty else '')})
    finally:
        subprocess.run(['docker', 'rm', cid], capture_output=True)
    return findings


def scan_harness(tasks):
    """The harness layer: the addendum and continuation message as the agent gets them for each task, and every file
    of the skill cards."""
    findings = []
    texts = [('harness/addendum[%s]' % task, rba_harness.render_addendum(task)) for task in tasks]
    texts.append(('harness/continuation', rba_harness.continuation_message()))
    for label, text in texts:
        findings += [f for f in scan_text(label, text) if f['reason'] not in HARNESS_ALLOWED]
    for path in sorted(p for p in rba_harness.SKILLS_SOURCE.rglob('*') if p.is_file()):
        if '__pycache__' in path.parts:
            continue
        label = 'harness/skills/' + path.relative_to(rba_harness.SKILLS_SOURCE).as_posix()
        findings += [f for f in scan_file(path, label) if f['reason'] not in HARNESS_ALLOWED]
        text = _text(path) or ''
        for pattern, reason in SKILL_TOKENS:
            for match in re.finditer(pattern, text):
                findings.append({'file': label, 'line': text.count('\n', 0, match.start()) + 1,
                                 'match': match.group(0)[:80], 'reason': reason})
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tasks', nargs='+', type=Path)
    parser.add_argument('--image', action='append', default=[], metavar='TASK=TAG',
                        help='also scan a built image of a task (task directory name = image tag)')
    args = parser.parse_args()
    findings = []
    for task in args.tasks:
        findings += [dict(f, task=task.name) for f in scan_task(task)]
    findings += [dict(f, task='harness') for f in scan_harness([task.name for task in args.tasks])]
    by_name = {task.name: task for task in args.tasks}
    for item in args.image:
        name, _, tag = item.partition('=')
        if name not in by_name or not tag:
            parser.error('--image %s: expected <task>=<tag> for one of the tasks given' % item)
        findings += [dict(f, task=name, image=tag) for f in scan_image(tag, by_name[name])]
    print(json.dumps(findings, indent=1))
    sys.exit(1 if findings else 0)


if __name__ == '__main__':
    main()
