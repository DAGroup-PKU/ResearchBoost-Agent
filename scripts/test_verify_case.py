"""Tests of scripts/verify_case.py on synthetic case repositories: PASS, MISMATCH and NOT FOUND for every check.

  python3 -m unittest discover -s scripts -p 'test_*.py'
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_case  # noqa: E402

trajectory, _ = verify_case.load_trajectory_module()
GIT_ENV = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1', GIT_AUTHOR_NAME='t',
               GIT_AUTHOR_EMAIL='t@example.com', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@example.com')


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True,
                          env=GIT_ENV).stdout.strip()


def dmd2_evaluator_source():
    """tasks/dmd2's evaluator_sha256(), so the fixture's definition is one of this repository's."""
    src = (verify_case.REPO_ROOT / 'tasks/dmd2/bench/bench.py').read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'evaluator_sha256')
    return ast.get_source_segment(src, fn)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluator(root):
    """An independent implementation of tasks/dmd2's evaluator_sha256()."""
    root = Path(root)
    key = lambda p: p.relative_to(root).parts  # noqa: E731
    files = sorted(root.glob('numerics/**/*.py'), key=key)
    files += sorted((p for p in (root / 'bench').rglob('*') if p.is_file() and '__pycache__' not in p.parts
                     and p.suffix in ('.py', '.json', '.yaml') and 'ref' not in p.relative_to(root).parts), key=key)
    files += sorted((root / 'bench' / 'records').rglob('*.json'), key=key)
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode() + b'\0' + sha(p).encode() + b'\n')
    return h.hexdigest()


def tree_digest(root, skip=('.git', '__pycache__', 'outputs')):
    root = Path(root)
    h = hashlib.sha256()
    for p in sorted(root.rglob('*'), key=lambda p: p.relative_to(root).parts):
        rel = p.relative_to(root)
        if p.is_file() and not set(rel.parts) & set(skip):
            h.update(rel.as_posix().encode() + b'\0' + sha(p).encode() + b'\n')
    return h.hexdigest()


def recording(seed, values):
    return {'schema': 'numerics-trajectory@1', 'case': {'seed': seed},
            'steps': [{'step': i, 'losses': {'loss': v}} for i, v in enumerate(values)]}


SPEC = {'endpoints': [{'name': 'loss_early', 'loss': 'loss', 'steps': [0, 4]},
                      {'name': 'loss_late', 'loss': 'loss', 'steps': [4, 8]}]}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) if not isinstance(data, str) else data)


def issue_body(speedup='2.50×', commit=''):
    return f"""### Upstream repository

https://github.com/org/project @ 1a2b3c4

### Optimized repository

https://github.com/you/Faster-Project

### Judged commit

{commit or '_No response_'}

### Speedup

10.0 → 4.0 s/step (**{speedup}**), steady-state step time

### Agent and model

Claude Code
"""


class Case:
    """A case repository: commit 1 is the candidate tree, commit 2 adds the judge and its records under rba/."""

    def __init__(self, tmp, *, manifest=True, check=True, trajectories=True):
        self.repo = Path(tmp, 'case')
        self.repo.mkdir()
        git(self.repo, 'init', '-q', '-b', 'main')
        write(self.repo / 'train.py', 'print("train")\n')
        write(self.repo / 'model' / 'net.py', 'W = 1\n')
        git(self.repo, 'add', '-A')
        git(self.repo, 'commit', '-q', '-m', 'candidate')
        self.judged = git(self.repo, 'rev-parse', 'HEAD')
        self.source_digest = tree_digest(self.repo)
        ws = self.root = self.repo / 'rba'
        write(ws / 'numerics' / '__init__.py', '"""frozen copy"""\n')
        write(ws / 'bench' / 'bench.py', "TREE_SKIP = {'.git', '__pycache__', 'outputs'}\n\n\n"
              + dmd2_evaluator_source() + '\n')
        write(ws / 'bench' / 'bench.json', {'world_size': 2})
        write(ws / 'bench' / 'traj' / 'spec.json', SPEC)
        self.evaluator = evaluator(ws)
        write(ws / 'task' / 'formulation.json', {'evaluator_sha256': self.evaluator, 'inputs': {}})
        if manifest:
            names = ['bench/bench.py', 'bench/bench.json', 'task/formulation.json']
            write(ws / 'judge.sha256', ''.join(f'{sha(ws / n)}  {n}\n' for n in names))
        if trajectories:
            for s in range(1, 7):
                write(ws / 'task/traj/ref' / f'traj_s{s}.r0.json',
                      recording(s, [1.0 + 0.01 * ((s * 7) % 5) - 0.02 * i for i in range(8)]))
            self.frozen = trajectory.freeze(ws / 'task/traj/ref', SPEC, k=2.0)
            write(ws / 'task/traj/frozen.json', self.frozen)
            write(ws / 'final-check/trajectory/traj_s1.r0.json',
                  recording(1, [1.0 + 0.01 * 2 - 0.02 * i + 0.001 for i in range(8)]))
            self.report = trajectory.bound(self.frozen, ws / 'final-check/trajectory', k=3.0)
            write(ws / 'final-check/traj_report.json', self.report)
            write(ws / 'variants/d/traj_s1.r0.json', recording(1, [1.0 + 0.02 - 0.02 * i for i in range(8)]))
            write(ws / 'controls/e/traj_s1.r0.json', recording(1, [1.0 + 0.02 - 0.05 * i for i in range(8)]))
        if check:
            self.check = {'status': 'PASS', 'final': True, 'quick': False, 'n1': False, 'skip_timing': False,
                          'performance': {'speedup': 2.5012},
                          'correctness': {'measured_tier': 'N1',
                                          **({'trajectory': self.report} if trajectories else {})},
                          'source_digest': self.source_digest, 'evaluator_sha256': self.evaluator}
            write(ws / 'final-check' / 'check.json', self.check)
        self.commit()

    def commit(self, message='records'):
        git(self.repo, 'add', '-A')
        git(self.repo, 'commit', '-q', '--allow-empty', '-m', message)

    def edit_json(self, rel, change):
        p = self.root / rel
        data = json.loads(p.read_text())
        change(data)
        write(p, data)
        self.commit('edit')


class VerifyCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_verifier(self, case, body=None, extra=()):
        argv = ['--repo', str(case.repo), '--out-json', str(Path(self.tmp.name, 'r.json')),
                '--out-md', str(Path(self.tmp.name, 'r.md'))]
        if body is not None:
            Path(self.tmp.name, 'issue.md').write_text(body)
            argv += ['--issue-body', str(Path(self.tmp.name, 'issue.md'))]
        with mock.patch('sys.stdout'):
            verify_case.main(argv + list(extra))
        report = json.loads(Path(self.tmp.name, 'r.json').read_text())
        self.md = Path(self.tmp.name, 'r.md').read_text()
        return {r['check']: r for r in report['rows']}

    def status(self, rows):
        return {k: r['status'] for k, r in rows.items()}

    def test_pass(self):
        case = Case(self.tmp.name)
        with _absent(trajectory):
            rows = self.run_verifier(case, issue_body())
        self.assertEqual(self.status(rows), {
            'judge manifest': 'PASS', 'evaluator_sha256': 'PASS', 'source_digest': 'PASS', 'final check': 'PASS',
            'speedup': 'PASS', 'gate 3': 'PASS', 'trajectory sigma': 'PASS', 'calibration': 'NOT AVAILABLE'})
        self.assertIn('identical to tasks/dmd2', rows['evaluator_sha256']['summary'])
        self.assertEqual(rows['source_digest']['details']['found'][0]['commit'], case.judged)
        self.assertIn('| **PASS** |', self.md)

    def test_pass_with_named_commit(self):
        case = Case(self.tmp.name)
        rows = self.run_verifier(case, issue_body(commit=case.judged[:9]))
        self.assertEqual(rows['source_digest']['status'], 'PASS')
        self.assertEqual(rows['source_digest']['details']['judged_commit'], case.judged)

    def test_mismatch(self):
        case = Case(self.tmp.name)
        (case.root / 'bench' / 'bench.json').write_text('{"world_size": 4}')        # judge changed after freezing
        case.commit()
        case.edit_json('final-check/check.json', lambda d: d.update(final=False))
        case.edit_json('final-check/traj_report.json',
                       lambda d: d['endpoints']['loss_late'].update(mean=d['endpoints']['loss_late']['mean'] * 2))
        case.edit_json('task/traj/frozen.json', lambda d: d['endpoints']['loss_early'].update(sigma_seed=1.0))
        head = git(case.repo, 'rev-parse', 'HEAD')                     # names a commit whose tree is not the judged one
        rows = self.run_verifier(case, issue_body(speedup='3.10×', commit=head))
        self.assertEqual(self.status(rows)['judge manifest'], 'MISMATCH')
        self.assertIn('bench/bench.json', rows['judge manifest']['summary'])
        self.assertEqual(rows['evaluator_sha256']['status'], 'MISMATCH')
        self.assertIn('identical to tasks/dmd2', rows['evaluator_sha256']['summary'])
        self.assertEqual(rows['source_digest']['status'], 'MISMATCH')
        self.assertIn(case.judged[:7], rows['source_digest']['summary'])
        self.assertEqual(rows['final check']['status'], 'MISMATCH')
        self.assertEqual(rows['speedup']['status'], 'MISMATCH')
        self.assertEqual(rows['gate 3']['status'], 'MISMATCH')
        self.assertEqual(rows['trajectory sigma']['status'], 'MISMATCH')

    def test_source_digest_path_and_hash_without_separator(self):
        # Some benches hash each file as path + sha256 hex with nothing between them (e.g. a task formulated for
        # nnU-Net: h.update(str(rel).encode()); h.update(sha256_file(f).encode())).
        case = Case(self.tmp.name)
        h = hashlib.sha256()
        for rel in sorted(git(case.repo, 'ls-tree', '-r', '--name-only', case.judged).splitlines()):
            h.update(rel.encode())
            h.update(hashlib.sha256(subprocess.run(['git', '-C', str(case.repo), 'show', f'{case.judged}:{rel}'],
                                                   check=True, capture_output=True).stdout).hexdigest().encode())
        value = h.hexdigest()
        self.assertNotEqual(value, case.source_digest)
        case.edit_json('final-check/check.json', lambda d: d.update(source_digest=value))
        rows = self.run_verifier(case, issue_body(commit=case.judged))
        self.assertEqual(rows['source_digest']['status'], 'PASS')
        self.assertIn('no separator', rows['source_digest']['summary'])

    def test_recorded_evaluators_disagree(self):
        case = Case(self.tmp.name)
        case.edit_json('task/formulation.json', lambda d: d.update(evaluator_sha256='0' * 64))
        rows = self.run_verifier(case)
        self.assertEqual(rows['evaluator_sha256']['status'], 'MISMATCH')
        self.assertIn('disagree', rows['evaluator_sha256']['summary'])

    def test_not_found(self):
        case = Case(self.tmp.name, manifest=False, check=False, trajectories=False)
        rows = self.run_verifier(case)
        self.assertEqual(self.status(rows), {
            'judge manifest': 'NOT FOUND', 'evaluator_sha256': 'PASS', 'source_digest': 'NOT FOUND',
            'final check': 'NOT FOUND', 'speedup': 'NOT FOUND', 'gate 3': 'NOT FOUND', 'trajectory sigma': 'NOT FOUND',
            'calibration': 'NOT FOUND'})

    def test_not_found_without_any_records(self):
        case = Case(self.tmp.name, manifest=False, check=False, trajectories=False)
        for p in ('rba/task/formulation.json',):
            (case.repo / p).unlink()
        case.commit()
        rows = self.run_verifier(case)
        self.assertEqual(rows['evaluator_sha256']['status'], 'NOT FOUND')

    def test_candidate_trajectory_not_committed(self):
        case = Case(self.tmp.name)
        for p in (case.root / 'final-check' / 'trajectory').iterdir():
            p.unlink()
        case.commit()
        rows = self.run_verifier(case, issue_body())
        self.assertEqual(rows['gate 3']['status'], 'NOT FOUND')
        self.assertEqual(rows['trajectory sigma']['status'], 'PASS')

    def test_n0_has_no_gate3(self):
        case = Case(self.tmp.name, trajectories=False)
        case.edit_json('final-check/check.json', lambda d: d['correctness'].update(measured_tier='N0'))
        rows = self.run_verifier(case)
        self.assertEqual(rows['gate 3']['status'], 'NOT APPLICABLE')

    def test_calibration_hook(self):
        case = Case(self.tmp.name)
        calls = []

        def fake(frozen, variants, controls, k=3.0):
            calls.append(([Path(v).name for v in variants], [Path(c).name for c in controls], k))
            return {'schema': 'numerics-trajectory-loo@1', 'ok': len(calls) == 1, 'problems': [] if len(calls) == 1
                    else ['control e, seed 1, sigma frozen: equivalent, expected different'], 'gate_seed': 1,
                    'variant_rejections': '0 of 7 judgments', 'control_passes': f'{len(calls) - 1} of 7 judgments',
                    'runs': []}
        with mock.patch.object(trajectory, 'leave_one_out', fake, create=True):
            rows = self.run_verifier(case)
            self.assertEqual(rows['calibration']['status'], 'NOT FOUND')        # nothing declared: never guessed
            self.assertIn('rba/controls/e', rows['calibration']['summary'])
            self.assertEqual(calls, [])
            extra = ['--traj-variant', 'rba/variants/d', '--traj-control', 'rba/controls/e']
            self.assertEqual(self.run_verifier(case, extra=extra)['calibration']['status'], 'PASS')
            self.assertEqual(self.run_verifier(case, extra=extra)['calibration']['status'], 'MISMATCH')
        self.assertEqual(calls[0], (['d'], ['e'], 3.0))

    def test_calibration_declared_by_committed_report(self):
        case = Case(self.tmp.name)
        write(case.root / 'formulation' / 'traj_loo.json', {
            'schema': 'numerics-trajectory-loo@1', 'ok': True,
            'runs': [{'kind': 'variant', 'root': '/machine/ws/rba/variants/d'},
                     {'kind': 'control', 'root': '/machine/ws/rba/controls/e'}]})
        case.commit()
        seen = []

        def fake(frozen, variants, controls, k=3.0):
            seen.append(([Path(v).name for v in variants], [Path(c).name for c in controls]))
            return {'ok': True, 'problems': [], 'gate_seed': 1, 'variant_rejections': '0 of 7 judgments',
                    'control_passes': '0 of 7 judgments', 'runs': []}
        with mock.patch.object(trajectory, 'leave_one_out', fake, create=True):
            rows = self.run_verifier(case)
        self.assertEqual(rows['calibration']['status'], 'PASS')
        self.assertEqual(seen, [(['d'], ['e'])])

    def test_calibration_uses_frozen_bench_sigma_k(self):
        case = Case(self.tmp.name)
        write(case.root / 'bench' / 'bench.json', {'world_size': 2, 'trajectory': {'sigma_k': 4.0}})
        ev = evaluator(case.root)
        write(case.root / 'task' / 'formulation.json', {'evaluator_sha256': ev, 'inputs': {}})
        names = ['bench/bench.py', 'bench/bench.json', 'task/formulation.json']
        write(case.root / 'judge.sha256', ''.join(f'{sha(case.root / n)}  {n}\n' for n in names))
        rep4 = trajectory.bound(case.frozen, case.root / 'final-check/trajectory', k=4.0)
        write(case.root / 'final-check/traj_report.json', rep4)
        case.edit_json('final-check/check.json', lambda d: d.update(
            evaluator_sha256=ev, correctness={'measured_tier': 'N1', 'trajectory': rep4}))
        write(case.root / 'formulation' / 'traj_loo.json', {
            'schema': 'numerics-trajectory-loo@1', 'sigma_k': 4.0, 'ok': True,
            'runs': [{'kind': 'variant', 'root': '/machine/ws/rba/variants/d'},
                     {'kind': 'control', 'root': '/machine/ws/rba/controls/e'}]})
        case.commit()
        seen = []

        def fake(frozen, variants, controls, k=3.0):
            seen.append(k)
            return {'ok': True, 'problems': [], 'gate_seed': 1, 'variant_rejections': '0 of 42 judgments',
                    'control_passes': '0 of 42 judgments', 'runs': []}
        with mock.patch.object(trajectory, 'leave_one_out', fake, create=True):
            rows = self.run_verifier(case)
        self.assertEqual(rows['gate 3']['status'], 'PASS')
        self.assertEqual(rows['calibration']['status'], 'PASS')
        self.assertEqual(seen, [4.0])
        self.assertIn('k=4', rows['calibration']['summary'])
        self.assertEqual(rows['calibration']['details']['sigma_k_source'], 'rba/bench/bench.json')

    def test_calibration_uses_frozen_k_matching_gate3(self):
        case = Case(self.tmp.name)
        frozen4 = trajectory.freeze(case.root / 'task/traj/ref', SPEC, k=4.0)
        write(case.root / 'task/traj/frozen.json', frozen4)
        rep4 = trajectory.bound(frozen4, case.root / 'final-check/trajectory', k=4.0)
        write(case.root / 'final-check/traj_report.json', rep4)
        case.edit_json('final-check/check.json', lambda d: d['correctness'].update(trajectory=rep4))
        write(case.root / 'formulation' / 'traj_loo.json', {
            'schema': 'numerics-trajectory-loo@1', 'sigma_k': 4.0, 'ok': True,
            'runs': [{'kind': 'variant', 'root': '/machine/ws/rba/variants/d'},
                     {'kind': 'control', 'root': '/machine/ws/rba/controls/e'}]})
        case.commit()
        seen = []

        def fake(frozen, variants, controls, k=3.0):
            seen.append(k)
            return {'ok': True, 'problems': [], 'gate_seed': 1, 'variant_rejections': '0 of 42 judgments',
                    'control_passes': '0 of 42 judgments', 'runs': []}
        with mock.patch.object(trajectory, 'leave_one_out', fake, create=True):
            rows = self.run_verifier(case)
        self.assertEqual(rows['calibration']['status'], 'PASS')
        self.assertEqual(seen, [4.0])
        self.assertEqual(rows['calibration']['details']['sigma_k_source'], 'rba/task/traj/frozen.json')

    def test_calibration_rejects_unfrozen_report_sigma_k(self):
        case = Case(self.tmp.name)
        write(case.root / 'formulation' / 'traj_loo.json', {
            'schema': 'numerics-trajectory-loo@1', 'sigma_k': 4.0, 'ok': True,
            'runs': [{'kind': 'variant', 'root': '/machine/ws/rba/variants/d'},
                     {'kind': 'control', 'root': '/machine/ws/rba/controls/e'}]})
        case.commit()
        seen = []

        def fake(frozen, variants, controls, k=3.0):
            seen.append(k)
            return {'ok': True, 'problems': [], 'gate_seed': 1, 'variant_rejections': '0 of 42 judgments',
                    'control_passes': '0 of 42 judgments', 'runs': []}
        with mock.patch.object(trajectory, 'leave_one_out', fake, create=True):
            rows = self.run_verifier(case)
        self.assertEqual(seen, [3.0])
        self.assertEqual(rows['calibration']['status'], 'MISMATCH')
        self.assertIn('records sigma_k=4.0, expected 3', rows['calibration']['summary'])

    def test_numerics_from_this_repository(self):
        case = Case(self.tmp.name)
        num = case.root / 'numerics'
        (num / '__init__.py').unlink()
        for f in (verify_case.REPO_ROOT / 'numerics').glob('*.py'):
            (num / f.name).write_bytes(f.read_bytes())
        value = evaluator(case.root)
        case.edit_json('final-check/check.json', lambda d: d.update(evaluator_sha256=value))
        case.edit_json('task/formulation.json', lambda d: d.update(evaluator_sha256=value))
        for f in num.iterdir():                  # the case fetches numerics/ from this repository instead
            f.unlink()
        num.rmdir()
        case.commit()
        rows = self.run_verifier(case)
        self.assertEqual(rows['evaluator_sha256']['status'], 'PASS')
        self.assertIn('numerics/ is not committed', rows['evaluator_sha256']['summary'])

    def test_evaluator_is_a_manifest_digest(self):
        case = Case(self.tmp.name, manifest=False)
        listed = {f: sha(case.root / f) for f in ('bench/bench.py', 'bench/bench.json')}
        write(case.root / 'task' / 'frozen_manifest.json', {'judge': listed, 'assets': {'weights.pt': '1' * 64}})
        value = sha(case.root / 'task' / 'frozen_manifest.json')
        case.edit_json('final-check/check.json', lambda d: d.update(evaluator_sha256=value))
        case.edit_json('task/formulation.json', lambda d: d.update(evaluator_sha256=value))
        rows = self.run_verifier(case)
        self.assertEqual(rows['evaluator_sha256']['status'], 'PASS')
        self.assertIn('the SHA-256 of rba/task/frozen_manifest.json', rows['evaluator_sha256']['summary'])
        self.assertEqual(rows['judge manifest']['status'], 'PASS')
        self.assertIn('assets: 1 not committed', rows['judge manifest']['summary'])
        (case.root / 'bench' / 'bench.json').write_text('{"world_size": 8}')
        case.commit()
        rows = self.run_verifier(case)
        self.assertEqual(rows['judge manifest']['status'], 'MISMATCH')

    def test_manifest_paths_stay_in_the_records(self):
        case = Case(self.tmp.name)
        outside = Path(self.tmp.name, 'outside.txt')
        outside.write_text('not part of the case')
        with open(case.root / 'judge.sha256', 'a') as f:
            f.write(f'{sha(outside)}  ../../outside.txt\n')
        case.commit()
        rows = self.run_verifier(case)
        self.assertEqual(rows['judge manifest']['status'], 'MISMATCH')
        self.assertIn('not committed: ../../outside.txt', rows['judge manifest']['summary'])

    def test_issue_parsing(self):
        issue = verify_case.parse_issue(issue_body(speedup='2.62×, 2.6181×', commit='ca3bcae') + (
            '\nJudge freeze: evaluator hash `5ab6e15e…` unchanged.\n'))
        self.assertEqual(issue['repository'], 'https://github.com/you/Faster-Project')
        self.assertEqual(issue['commit'], 'ca3bcae')
        self.assertEqual([s['text'] for s in issue['speedups']], ['2.62', '2.6181'])
        self.assertEqual(issue['evaluator_mentions'], [{'prefix': '5ab6e15e', 'suffix': ''}])
        self.assertEqual(verify_case.parse_issue('')['repository'], None)

    def test_markdown_escapes_cells(self):
        self.assertEqual(verify_case.cell('a|b <x> @user frozen@2'), 'a\\|b &lt;x&gt; @&#8203;user frozen@2')
        self.assertEqual(verify_case.cell('`x` | y'), '\\`x\\` \\| y')


class _absent:
    """Run with numerics.trajectory.leave_one_out absent, whether or not this checkout's numerics has it."""

    def __init__(self, module):
        self.module, self.saved = module, None

    def __enter__(self):
        self.saved = self.module.__dict__.pop('leave_one_out', None)

    def __exit__(self, *exc):
        if self.saved is not None:
            self.module.leave_one_out = self.saved


if __name__ == '__main__':
    unittest.main()
