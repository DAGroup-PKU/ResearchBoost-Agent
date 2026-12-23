"""Run a list of Harbor trials of this bench one at a time on one host and write a one-line summary per trial.

Each trial is `task:agent[:model]`: a task directory name (llava, yoco, nanochat, bagel_sft, r3, gaussian_splatting, slime_grpo, slime_opd); a Harbor agent name (nop, oracle,
claude-code, ...), a custom agent's import path (module.path:ClassName, e.g. agents.dsh:DeepSeekHarness; the
repository root is on PYTHONPATH) or an alias from --agent-import-path NAME=module.path:ClassName; and the agent's
model if it takes one. Trials run in the order given, each as its own Harbor job under --jobs-dir, never two at a
time (the judge's timing gates assume one trial per host).

    python scripts/run_trials.py --env-file researchboost.env --smoke \\
        --trial yoco:nop --trial llava:nop
    python scripts/run_trials.py --env-file researchboost.env --secrets-env-file keys.env \\
        --agent-timeout-min 120 --trial llava:agents.claude_code_rba:ClaudeCodeRBA:anthropic/claude-opus-5-5 \\
        --trial llava:agents.dsh:DeepSeekHarness:deepseek/deepseek-flash

Options worth knowing:
  --smoke / --full          preparation mode (RESEARCHBOOST_SMOKE=1 prepares only what the quick check needs and
                            rewards smoke_quick_pass / smoke_bitwise; not a score). Default --full.
  --agent-timeout-min M     agent budget in minutes instead of the task's (shorter test runs, or longer runs):
                            Harbor 0.24 has no flag that sets [agent] timeout_sec directly, so this passes
                            --agent-timeout-multiplier M*60/timeout_sec. The rba harness states this budget in the
                            task statement in place of its "5 hours".
  --test-world-size N       test-only world size (docs/validation.md): RESEARCHBOOST_TEST_WORLD_SIZE=N, a note
                            appended to the task statement, and with --gpu-ids a Compose override that pins the
                            container to those GPUs. Results are not bench scores. It applies only to tasks whose own
                            GPU count (task.toml [environment] gpus) differs: llava, yoco and nanochat run on 2 GPUs
                            as they are, with no note and no test marker.
  --gpu-ids I,J,...         host GPUs for the trial container (as many as the trial's world size). The trial's
                            scratch (/tmp) is then <scratch root>/gpus-I-J-.../<task>, so trials on other GPUs of the
                            same host, of the same task too, keep their own.
  --cpus none|auto|LIST     with --gpu-ids: pin the container to CPUs (Compose cpuset). auto = each GPU's equal share
                            of its NUMA node's CPUs (sysfs local_cpulist), so that trials on other GPUs of the host
                            do not compete for the same cores; the timing gate is sensitive to host load. Default
                            none (the container may use every CPU).
  --trust-pack              test-only (llava, yoco): with a matching preparation pack, startup does not record the
                            reference twice and compare it with the pack (RESEARCHBOOST_PREP_TRUST_PACK=1); the
                            reference's quick check must still be bitwise identical to the pack's records. For a
                            machine type already seen at pack-match; the summary shows preparation=pack-trusted.
  --secrets-env-file F      KEY=VALUE lines (API keys, ANTHROPIC_BASE_URL, ...) added to Harbor's environment,
                            where Harbor's agents read them. The values never appear in what this script writes:
                            Harbor's output is redacted on the way to the log, and after each trial every file of
                            the job directory is scanned and redacted in place (the summary reports how many).
  --require-file F          checked before each trial; when it is missing, no further trial starts (e.g. a GPU
                            release flag).
  --harness rba|none        the bench's agent harness (agents/rba_harness.py) for the agents that have it (dsh,
                            ClaudeCodeRBA, ClaudeCodeNpm): rba (default) adds the round protocol, the skill cards and
                            goal-mode continuation; none is the plain task statement and one run. Passed as --ak
                            harness=..., together with the trial's effective agent timeout (--ak agent_timeout_sec)
                            for the deadline. Other agents run as Harbor has them (recorded as harness n/a).
  --api-pause-max-min M     for the agents with the harness (default 360): time lost to transient API errors
                            (connection dropped, timeouts, 5xx, overloaded) does not count against the budget, up
                            to M minutes per trial: the harness adds it to the deadline and enforces that work
                            deadline itself, and Harbor's agent timeout is set to budget + M + 10 min so that it
                            never cuts the run first. 0: off (Harbor's agent timeout is the budget).

When the task's main container exits during a trial (a failed startup preparation), Harbor 0.24 would keep polling
its healthcheck for the whole start period; the runner saves the container's log as main-container.log in the trial
directory and stops Harbor instead.

The summary line (also appended to --summary) has the job name, task, agent, model, mode, world size, harness, rewards,
exception type, the durations of environment setup (image build and container start), the startup preparation
(until the task's healthcheck passes), agent setup, agent run and verifier, the agent's tokens (all input including cached / cached input / output) and its
cost in USD. The same fields go to <jobs dir>/results.jsonl and results.csv. Tokens come from what Harbor recorded
for the trial (the agent result, filled from the agent's own report or its ATIF trajectory), or for dsh from its
session logs, which include subagents. Cost is the agent's own figure when it reports one (Claude Code: a list-price
equivalent, not a charge when it runs on a subscription token); otherwise tokens x scripts/model_prices.json (dsh),
each call at the rate of its time of day.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'tasks'
# Variables this script decides per run; an env file must not set them (Harbor's --env-file overrides the
# process environment).
RUNNER_VARIABLES = ('RESEARCHBOOST_SMOKE', 'RESEARCHBOOST_TEST_WORLD_SIZE', 'RESEARCHBOOST_PREP_TRUST_PACK')
DEFAULT_WORLD_SIZE = 4
# Agents that take the bench's harness kwargs (agents/rba_agent.py).
HARNESS_AGENTS = (
    'agents.antigravity_rba:AntigravityRBA',
    'agents.dsh:DeepSeekHarness',
    'agents.claude_code_rba:ClaudeCodeRBA',
    'agents.claude_code_npm:ClaudeCodeNpm',
    'agents.kimi_code_rba:KimiCodeRBA',
    'agents.codex_rba:CodexRBA',
    'agents.codex_npm:CodexNpm',
    'agents.codex_resume:CodexResume',
)
HARNESS_LABELS = {
    'agents.codex_resume:CodexResume': {'rba': 'rba-resumed'},
}
HARNESS_MODES = ('rba', 'none')
TEST_NOTE = ('Test configuration (not a bench score): this trial runs at world size {world} on {world} GPUs instead '
             'of the 4 described above, with the same per-GPU load. The judge in /opt/researchboost/ws is configured '
             'for it; bench/bench.json states the world size (and gradient accumulation) in effect.')
MIN_SECRET_LENGTH = 8
# Job names claimed on this host (one empty directory each): trials started in the same second from different jobs
# directories get different names, since results, reports and replays find a job by its name.
JOB_NAMES = Path('/tmp/researchboost-job-names')


def parse_env_file(path):
    """KEY=VALUE lines (optional `export `, quotes, comments), as python-dotenv reads simple files."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):].lstrip()
        key, sep, value = line.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key.strip()):
            raise ValueError('%s: not a KEY=VALUE line: %s' % (path, key.strip()[:40]))
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        values[key.strip()] = value
    return values


def parse_trial(spec, aliases):
    """task:agent[:model]. The agent is a Harbor agent name, an alias from --agent-import-path, or an import path
    module.path:ClassName (recognized by the dot in the module path; Harbor's agent names have none); the model is
    the rest."""
    task, sep, rest = spec.partition(':')
    agent, _, model = rest.partition(':')
    if '.' in agent:
        cls, _, model = model.partition(':')
        agent = '%s:%s' % (agent, cls) if cls else ''
    if not sep or not agent:
        raise ValueError('trial %r: expected task:agent[:model]' % spec)
    if not task or Path(task).name != task or not (TASKS / task / 'task.toml').is_file():
        raise ValueError('trial %r: no task %s under %s' % (spec, task, TASKS))
    return {'task': task, 'agent': aliases.get(agent, agent), 'label': agent.rpartition(':')[2] if '.' in agent
            else agent, 'model': model or None}


def agent_timeout_sec(task):
    text = (TASKS / task / 'task.toml').read_text()
    section = re.search(r'^\[agent\]\s*$(.*?)(?=^\[|\Z)', text, re.M | re.S)
    found = section and re.search(r'^timeout_sec\s*=\s*([0-9.]+)', section.group(1), re.M)
    if not found:
        raise ValueError('tasks/%s/task.toml has no [agent] timeout_sec' % task)
    return float(found.group(1))


def task_world_size(task):
    """The task's own GPU count ([environment] gpus of its task.toml)."""
    text = (TASKS / task / 'task.toml').read_text()
    section = re.search(r'^\[environment\]\s*$(.*?)(?=^\[|\Z)', text, re.M | re.S)
    found = section and re.search(r'^gpus\s*=\s*([0-9]+)', section.group(1), re.M)
    return int(found.group(1)) if found else DEFAULT_WORLD_SIZE


def trial_world(args, trial):
    """(world size, test configuration) of a trial: --test-world-size where it differs from the task's own GPU
    count (bagel_sft, r3, slime_grpo, slime_opd: 4), else the task's own (llava, yoco, nanochat: 2; gaussian_splatting: 1)."""
    own = task_world_size(trial['task'])
    if args.test_world_size and args.test_world_size != own:
        return args.test_world_size, True
    return own, False


def parse_cpulist(text):
    """'0-47,96-143' -> [(0, 47), (96, 143)]."""
    ranges = []
    for part in text.strip().split(','):
        if part:
            first, _, last = part.partition('-')
            ranges.append((int(first), int(last or first)))
    return ranges


def format_cpulist(cpus):
    """Sorted CPU numbers -> '0-11,96-107'."""
    out, cpus = [], sorted(set(cpus))
    for cpu in cpus:
        if out and cpu == out[-1][1] + 1:
            out[-1][1] = cpu
        else:
            out.append([cpu, cpu])
    return ','.join('%d-%d' % (a, b) if a != b else '%d' % a for a, b in out)


def host_gpu_cpulists():
    """{GPU index: its PCI device's local_cpulist} of this host (nvidia-smi and sysfs)."""
    query = subprocess.run(['nvidia-smi', '--query-gpu=index,pci.bus_id', '--format=csv,noheader'],
                           capture_output=True, text=True, check=True).stdout
    out = {}
    for line in query.strip().splitlines():
        index, bus = [x.strip() for x in line.split(',')]
        domain, _, rest = bus.lower().partition(':')
        out[index] = (Path('/sys/bus/pci/devices') / ('%s:%s' % (domain[-4:], rest)) / 'local_cpulist').read_text()
    return out


def gpu_cpuset(gpu_ids, cpulists):
    """The CPUs of these GPUs: each GPU gets an equal share of its NUMA node's CPUs (the GPUs sharing a local_cpulist
    split each of its ranges in GPU order, so a hyperthread pair stays with one GPU), and the trial their union.
    Trials on other GPUs of the host then never compete for the same cores (data loading, tokenization, compile
    workers), which the timing gate is sensitive to."""
    cpus = []
    for gpu in gpu_ids:
        node = sorted((g for g, text in cpulists.items() if text == cpulists[gpu]), key=int)
        position, share = node.index(gpu), len(node)
        for first, last in parse_cpulist(cpulists[gpu]):
            size = (last - first + 1) // share
            cpus += range(first + position * size, first + (position + 1) * size)
    return format_cpulist(cpus)


def gpu_override(path, gpu_ids, cpuset=None, scratch=None):
    """Compose override that pins the main service to these GPUs (and, with cpuset, to these CPUs; with scratch, gives
    it this host directory as /tmp). Harbor 0.24's Docker backend then drops its own count request (an explicit
    Compose GPU selection takes precedence) and ignores gpu_types. Compose merges service volumes by their target, so
    the scratch entry replaces the task's own /tmp mount."""
    ids = ', '.join('"%s"' % g for g in gpu_ids)
    Path(path).write_text(
        '# Generated by scripts/run_trials.py: pin the trial to GPUs %s%s.\n'
        'services:\n  main:\n%s%s    deploy:\n      resources:\n        reservations:\n          devices:\n'
        '            - driver: nvidia\n              device_ids: [%s]\n              capabilities: [gpu]\n'
        % (','.join(gpu_ids), ' and CPUs %s' % cpuset if cpuset else '',
           '    cpuset: "%s"\n' % cpuset if cpuset else '',
           '    volumes:\n      - %s\n' % json.dumps('%s:/tmp' % scratch) if scratch else '', ids))
    return path


def gpu_scratch(scratch_root, gpu_ids, task):
    """The trial's /tmp on the host when it runs on chosen GPUs: <scratch root>/gpus-<ids>/<task>. Every task's
    Compose file mounts <scratch root>/<task> and its startup empties it, so two trials of one task on one host would
    empty each other's; one directory per GPU set keeps them apart (and reuses it, emptied, for the next trial)."""
    return Path(scratch_root) / ('gpus-%s' % '-'.join(gpu_ids)) / task


def claim_job_name(prefix, names=JOB_NAMES, now=datetime.now, sleep=time.sleep):
    """<prefix>-MMDD-HHMMSS, not yet used on this host: claimed by creating an empty directory under names (shared by
    every user, like /tmp); a name taken in the same second waits for the next one."""
    if not names.is_dir():
        names.mkdir(parents=True, exist_ok=True)
        try:
            names.chmod(0o1777)
        except PermissionError:
            pass
    while True:
        job = '%s-%s' % (prefix, now().strftime('%m%d-%H%M%S'))
        try:
            (names / job).mkdir()
            return job
        except FileExistsError:
            sleep(1)


def trial_harness(args, trial):
    """The harness a trial runs with: args.harness for the agents that have the harness (under the agent's own name
    for it, HARNESS_LABELS), else 'n/a'."""
    if trial['agent'] not in HARNESS_AGENTS:
        return 'n/a'
    return HARNESS_LABELS.get(trial['agent'], {}).get(args.harness, args.harness)


API_PAUSE_MAX_MIN = 360         # API-error time does not count against the agent's working budget
GPU_WAIT_PAUSE_MAX_MIN = 240    # oversub-v2: dedicated 4 h GPU queue-wait pause cap, decoupled from API pause
HARBOR_TIMEOUT_MARGIN_MIN = 10  # Harbor's agent timeout beyond the harness's latest work deadline


def effective_agent_timeout_sec(args, task):
    return args.agent_timeout_min * 60 if args.agent_timeout_min else agent_timeout_sec(task)


def api_pause_max_min(args, trial):
    """The API pause the trial's harness may add to its deadline (0 for agents without the harness)."""
    return args.api_pause_max_min if trial_harness(args, trial) != 'n/a' else 0.0


def gpu_wait_pause_max_min(args, trial):
    if trial_harness(args, trial) == 'n/a':
        return 0.0
    env_s = os.environ.get('GPU_WAIT_PAUSE_MAX_SEC', '').strip()
    if env_s:
        return max(0.0, float(env_s) / 60.0)
    has_sock = bool(os.environ.get('RBB_HOST_LEASE_SOCK') or os.environ.get('GPU_LEASE_SOCK'))
    return GPU_WAIT_PAUSE_MAX_MIN if has_sock else 0.0


def harbor_timeout_sec(args, trial):
    """Harbor's agent timeout: the budget, plus API pause + oversub GPU-wait pause allowance and margin."""
    pause = api_pause_max_min(args, trial) + gpu_wait_pause_max_min(args, trial)
    return effective_agent_timeout_sec(args, trial['task']) + (pause + HARBOR_TIMEOUT_MARGIN_MIN) * 60 * (pause > 0)


def harbor_command(args, trial, job, override=None):
    command = [args.harbor, 'run', '-p', str(TASKS), '-i', trial['task'], '-a', trial['agent'],
               '--env-file', str(args.env_file), '-n', '1', '-k', '1', '-o', str(args.jobs_dir),
               '--job-name', job, '-y']
    if trial['model']:
        command += ['-m', trial['model']]
    if args.agent_timeout_min or api_pause_max_min(args, trial) or gpu_wait_pause_max_min(args, trial):
        command += ['--agent-timeout-multiplier',
                    '%.6g' % (harbor_timeout_sec(args, trial) / agent_timeout_sec(trial['task']))]
    if trial_harness(args, trial) != 'n/a':
        command += ['--ak', 'harness=%s' % args.harness,
                    '--ak', 'agent_timeout_sec=%.6g' % effective_agent_timeout_sec(args, trial['task'])]
        if api_pause_max_min(args, trial):
            command += ['--ak', 'api_pause_max_min=%.6g' % api_pause_max_min(args, trial)]
    for path in args.extra_docker_compose + ([override] if override else []):
        command += ['--extra-docker-compose', str(path).replace('{task}', trial['task'])]
    world, test = trial_world(args, trial)
    if test:
        command += ['--extra-instruction', TEST_NOTE.format(world=world)]
    return command + list(args.harbor_args)




def redact(text, secrets):
    for value in secrets:
        text = text.replace(value, '<redacted>')
    return text


def redact_tree(root, secrets):
    """Replace secret values in every file under root; returns the files changed."""
    changed = []
    if not secrets:
        return changed
    needles = [s.encode() for s in secrets]
    for path in sorted(p for p in Path(root).rglob('*') if p.is_file() and not p.is_symlink()):
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if any(n in data for n in needles):
            for n in needles:
                data = data.replace(n, b'<redacted>')
            path.write_bytes(data)
            changed.append(str(path))
    return changed


# Credential files that must never remain in a job directory.
FORBIDDEN_FILE_NAMES = ('.credentials.json',)


def forbidden_files(root):
    """Paths under root whose name is in FORBIDDEN_FILE_NAMES."""
    return sorted(str(p) for name in FORBIDDEN_FILE_NAMES for p in Path(root).rglob(name))


def main_container(trial_dir):
    """Harbor's Compose project of a trial is `<trial name, lower case>__env`; the task container is its `main`."""
    return '%s__env-main-1' % Path(trial_dir).name.lower()


def container_state(name, docker='docker'):
    """(status, exit code) of a container, or None when it does not exist."""
    done = subprocess.run([docker, 'inspect', '-f', '{{.State.Status}} {{.State.ExitCode}}', name],
                          capture_output=True, text=True)
    if done.returncode:
        return None
    status, code = done.stdout.split()
    return status, int(code)


def watch_main_container(job_dir, process, stop, notes, interval=60, docker='docker'):
    """Harbor 0.24 keeps polling the task's healthcheck for its whole start period (6 h here) even after the main
    container has exited, which is how a failed startup preparation ends. When the main container has stayed exited
    with a non-zero code for two polls, save its log into the trial directory and stop Harbor (it then tears the
    trial down and records the cancellation)."""
    seen = {}
    while not stop.wait(interval):
        for trial in (p for p in Path(job_dir).glob('*') if (p / 'config.json').is_file()):
            if (trial / 'result.json').exists():
                continue
            name = main_container(trial)
            state = container_state(name, docker)
            if not state or state[0] != 'exited' or state[1] == 0:
                seen.pop(name, None)
                continue
            seen[name] = seen.get(name, 0) + 1
            if seen[name] < 2 or process.poll() is not None:
                continue
            with open(trial / 'main-container.log', 'w') as log:
                subprocess.run([docker, 'logs', '--tail', '400', name], stdout=log, stderr=subprocess.STDOUT)
            notes.append('main container exited with code %d during the trial (log: %s/main-container.log); '
                         'stopped Harbor' % (state[1], trial.name))
            process.terminate()
            return




def watch_stable_snapshots(job_dir, task, stop, interval=30, docker='docker'):
    """While the trial's main container is up (after /run/researchboost-ready), periodically run
    scripts/stable_snapshot.py inside it as root at idle CPU priority so every full-check PASS by the agent is
    snapshotted into root-only /var/lib/researchboost/stable/sNNN for final_fallback.py."""
    script_path = ROOT / 'scripts/stable_snapshot.py'
    if not script_path.is_file():
        return
    script_bytes = script_path.read_bytes()
    while not stop.wait(interval):
        for trial in (p for p in Path(job_dir).glob('*') if (p / 'config.json').is_file()):
            if (trial / 'result.json').exists():
                continue
            name = main_container(trial)
            state = container_state(name, docker)
            if not state or state[0] != 'running':
                continue
            ready = subprocess.run([docker, 'exec', name, 'test', '-f', '/run/researchboost-ready'],
                                   capture_output=True)
            if ready.returncode != 0:
                continue
            r = subprocess.run(
                [docker, 'exec', '-i', '-u', '0', name, 'nice', '-n', '19',
                 '/usr/bin/python3', '-I', '-', '--task', task],
                input=script_bytes, capture_output=True, timeout=1800,
            )
            out = (r.stdout + r.stderr).decode(errors='replace').strip()
            if out:
                with open(trial / 'stable-snapshots.log', 'a') as slog:
                    slog.write(out + '\n')


def _time(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')) if value else None


def _seconds(span):
    if not span or not span.get('started_at') or not span.get('finished_at'):
        return None
    return (_time(span['finished_at']) - _time(span['started_at'])).total_seconds()


def preparation_seconds(data):
    """The startup preparation: Harbor 0.24 waits for the task's healthcheck after the environment start and before
    the agent setup, outside both timing spans. From the end of the environment start to the start of the agent setup
    (or to the exception, when preparation failed)."""
    started = (data.get('environment_setup') or {}).get('finished_at')
    ended = ((data.get('agent_setup') or {}).get('started_at') or (data.get('agent_execution') or {}).get('started_at')
             or (data.get('exception_info') or {}).get('occurred_at') or data.get('finished_at'))
    if not started or not ended:
        return None
    return max(0.0, (_time(ended) - _time(started)).total_seconds())


PHASES = (('environment_setup', 'environment_setup'), ('preparation', None), ('agent_setup', 'agent_setup'),
          ('agent', 'agent_execution'), ('verifier', 'verifier'))
PRICES = ROOT / 'scripts/model_prices.json'
# Claude Code computes its reported cost from list prices; on a subscription (OAuth) token it is not a charge.
AGENT_COST = 'agent-reported (list-price equivalent; not a charge on a subscription token)'
CSV_FIELDS = ('finished', 'job', 'trial', 'task', 'agent', 'model', 'mode', 'world_size', 'harness', 'rewards',
              'exception', 'harbor_exit', 'preparation', 'environment_setup_s', 'preparation_s', 'agent_setup_s',
              'agent_s', 'verifier_s', 'total_s', 'turns', 'continuations', 'tool_calls', 'stop_reason',
              'api_error_turns', 'api_pause_s',
              'input_tokens', 'cached_input_tokens', 'output_tokens', 'cost_usd', 'cost_source', 'token_source')


def trial_summary(job_dir):
    """Rewards, exception type, phase durations and the agent's recorded usage of the job's (single) trial."""
    results = sorted(Path(job_dir).glob('*/result.json'))
    if not results:
        return {'trial': None, 'trial_dir': None, 'rewards': None, 'exception': 'NoTrialResult', 'durations_s': {},
                'agent_result': None}
    data = json.loads(results[-1].read_text())
    durations = {name: _seconds(data.get(key)) if key else preparation_seconds(data) for name, key in PHASES}
    durations['total'] = _seconds(data)
    return {'trial': data.get('trial_name'), 'trial_dir': results[-1].parent,
            'rewards': (data.get('verifier_result') or {}).get('rewards'),
            'exception': (data.get('exception_info') or {}).get('exception_type'), 'durations_s': durations,
            'agent_result': data.get('agent_result'), 'preparation': preparation_source(results[-1].parent)}


def completion_error(args, trial, result):
    """Check actual trial output, including exploration runs without a verifier."""
    if result['exception']:
        return result['exception']
    root = result['trial_dir']
    if trial['agent'] in HARNESS_AGENTS and args.harness == 'rba':
        harness = harness_summary(result)
        if not harness:
            path = root / 'agent/rba/harness.json'
            harness = json.loads(path.read_text()) if path.is_file() else {}
        if harness.get('harness') != 'rba' or not harness.get('turns'):
            return 'MissingRBAHarness'
    if '--disable-verification' not in args.harbor_args:
        if not result['rewards']:
            return 'MissingVerifierRewards'
    elif os.environ.get('RBB_HOST_LEASE_SOCK'):
        artifacts = root / 'artifacts'
        import tomllib
        config = tomllib.loads((TASKS / trial['task'] / 'task.toml').read_text())
        checkout = config['environment']['workdir'].lstrip('/')
        repos = ('slime', 'sglang', 'Megatron-LM') if trial['task'] in ('slime_grpo', 'slime_opd') else ('.',)
        if not ((artifacts / checkout).is_dir()
                and all((artifacts / checkout / repo / '.git').is_dir() for repo in repos)
                and (artifacts / 'submission/switches.json').is_file()
                and (artifacts / 'opt/candidate-env/bin').is_dir()):
            return 'MissingReplayArtifacts'
    return None


def harness_summary(result):
    """Turns, continuations, tool calls and why the agent stopped, as the bench's agent wrappers record them in the
    agent result's metadata (researchboost_harness); None for agents without the harness."""
    metadata = (result.get('agent_result') or {}).get('metadata') or {}
    harness = metadata.get('researchboost_harness')
    return harness if isinstance(harness, dict) else None


def preparation_source(trial_dir):
    """How startup prepared the judge (full, pack-match, pack-trusted, pack-local-trajectories or smoke), from the
    task's ready.json, which the verifier keeps in its logs; None without a verifier phase."""
    try:
        ready = json.loads((Path(trial_dir) / 'verifier' / 'ready.json').read_text())
    except (OSError, ValueError):
        return None
    return (ready.get('preparation') or {}).get('mode') or ready.get('mode')


def load_prices(path=PRICES):
    return json.loads(Path(path).read_text())['models'] if Path(path).is_file() else {}


def price_key(model):
    """Harbor's provider/model form: dsh records `deepseek-flash`, Harbor `deepseek/deepseek-flash`."""
    if model and '/' not in model and model.startswith('deepseek'):
        return 'deepseek/' + model
    return model


def is_peak(entry, when):
    """Whether a time (UTC datetime) falls in the model's peak hours; False without a peak schedule."""
    schedule = entry.get('peak_hours_utc')
    if not schedule or when is None:
        return False
    return when.weekday() in entry.get('peak_weekdays', range(5)) and any(a <= when.hour < b for a, b in schedule)


def message_cost(entry, input_tokens, cached_tokens, output_tokens, when=None):
    """USD for one model call: uncached input, cached input and output at the rates in effect at `when` (peak rates
    when the time is unknown and the model has a peak schedule: an upper bound)."""
    if entry.get('peak_hours_utc'):
        rates = entry.get('peak') if when is None or is_peak(entry, when) else entry.get('off_peak')
    else:
        rates = entry.get('rates')
    if not rates or any(rates.get(k) is None for k in ('input', 'cached_input', 'output')):
        return None
    return (input_tokens * rates['input'] + cached_tokens * rates['cached_input'] + output_tokens * rates['output']) / 1e6


def dsh_session_usage(trial_dir):
    """Every model call in dsh's own session logs (agent/dsh/sessions/**.jsonl), subagent sessions included:
    [(UTC time, model, uncached input, cached input, output)]. dsh's inputTokens excludes cache reads."""
    calls = []
    root = Path(trial_dir) / 'agent' / 'dsh' / 'sessions'
    for path in sorted(root.rglob('*.jsonl')) if root.is_dir() else []:
        with path.open(errors='replace') as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                data = record.get('data') if isinstance(record, dict) else None
                if record.get('type') != 'assistant/message' or not isinstance(data, dict):
                    continue
                usage = data.get('usage') or {}
                if not usage:
                    continue
                model = ((data.get('message') or {}).get('source') or {}).get('model')
                when = (datetime.fromtimestamp(record['time'] / 1000, timezone.utc)
                        if isinstance(record.get('time'), (int, float)) else None)
                calls.append((when, model, int(usage.get('inputTokens') or 0) + int(usage.get('cacheWriteTokens') or 0),
                              int(usage.get('cacheReadTokens') or 0), int(usage.get('outputTokens') or 0)))
    return calls


def usage_summary(result, model, prices):
    """Tokens and cost of a trial. Tokens: dsh's session logs when present (they include subagents), otherwise what
    Harbor recorded (the agent result, which agents fill from their own reports or the ATIF trajectory). Cost: what
    the agent reported (Claude Code reports its own); otherwise tokens x the price table (dsh). input_tokens counts
    all prompt tokens, cached ones included (Harbor's convention)."""
    agent = result.get('agent_result') or {}
    out = {'input_tokens': agent.get('n_input_tokens'), 'cached_input_tokens': agent.get('n_cache_tokens'),
           'output_tokens': agent.get('n_output_tokens'), 'cost_usd': agent.get('cost_usd'),
           'token_source': 'harbor agent result' if agent.get('n_input_tokens') is not None else None,
           'cost_source': AGENT_COST if agent.get('cost_usd') is not None else None}
    calls = dsh_session_usage(result['trial_dir']) if result.get('trial_dir') else []
    if calls:
        out.update(input_tokens=sum(c[2] + c[3] for c in calls), cached_input_tokens=sum(c[3] for c in calls),
                   output_tokens=sum(c[4] for c in calls),
                   token_source='dsh session logs (%d model calls, subagents included)' % len(calls))
    if out['cost_usd'] is None:
        entries = [prices.get(price_key(c[1] or model)) for c in calls]
        if calls and all(entries):
            costs = [message_cost(e, c[2], c[3], c[4], c[0]) for e, c in zip(entries, calls)]
            if None not in costs:
                out.update(cost_usd=round(sum(costs), 6), cost_source='price table, per call at its time of day')
        elif not calls and out['input_tokens'] is not None and prices.get(price_key(model)):
            cost = message_cost(prices[price_key(model)], out['input_tokens'] - (out['cached_input_tokens'] or 0),
                                out['cached_input_tokens'] or 0, out['output_tokens'] or 0)
            if cost is not None:
                out.update(cost_usd=round(cost, 6), cost_source='price table (peak rates: an upper bound)')
    return out


def summary_line(job, trial, args, result, returncode):
    durations = ' '.join('%s=%s' % (k, '%.1fmin' % (v / 60) if v is not None else '-')
                         for k, v in result['durations_s'].items())
    usage = result.get('usage') or {}
    harness = harness_summary(result) or {}
    turns = 'turns=%s continuations=%s' % (harness.get('turns', '-'), harness.get('continuations', '-'))
    if harness.get('api_error_turns'):
        turns += ' api_error_turns=%s api_pause=%.1fmin' % (harness['api_error_turns'],
                                                           (harness.get('api_pause_counted_sec') or 0) / 60)
    tokens = 'tokens=%s/%s/%s' % tuple('-' if usage.get(k) is None else usage[k]
                                       for k in ('input_tokens', 'cached_input_tokens', 'output_tokens'))
    cost = 'cost=%s' % ('-' if usage.get('cost_usd') is None else '$%.4f' % usage['cost_usd'])
    return ('%s job=%s task=%s agent=%s model=%s mode=%s world=%s harness=%s rewards=%s exception=%s preparation=%s '
            '%s %s %s(in/cached/out) %s harbor_exit=%d%s'
            % (datetime.now().astimezone().isoformat(timespec='seconds'), job, trial['task'], trial['label'],
               trial['model'] or '-', 'smoke' if args.smoke else 'full',
               trial_world(args, trial)[0], trial_harness(args, trial),
               json.dumps(result['rewards'], separators=(',', ':')) if result['rewards'] is not None else '-',
               result['exception'] or '-', result.get('preparation') or '-', durations, turns, tokens, cost,
               returncode,
               ' redacted_files=%d' % result['redacted'] if result.get('redacted') else ''))


def result_record(job, trial, args, result, returncode):
    """One row of <jobs dir>/results.jsonl and results.csv."""
    usage = result.get('usage') or {}
    record = {'finished': datetime.now().astimezone().isoformat(timespec='seconds'), 'job': job,
              'trial': result.get('trial'), 'task': trial['task'], 'agent': trial['agent'], 'model': trial['model'],
              'mode': 'smoke' if args.smoke else 'full', 'world_size': trial_world(args, trial)[0],
              'harness': trial_harness(args, trial), 'rewards': result['rewards'], 'exception': result['exception'],
              'harbor_exit': returncode, 'preparation': result.get('preparation')}
    harness = harness_summary(result) or {}
    record.update({k: harness.get(k) for k in ('turns', 'continuations', 'tool_calls', 'stop_reason',
                                               'api_error_turns')})
    record['api_pause_s'] = harness.get('api_pause_counted_sec')
    record.update({'%s_s' % k: v for k, v in result['durations_s'].items()})
    record.update({k: usage.get(k) for k in ('input_tokens', 'cached_input_tokens', 'output_tokens', 'cost_usd',
                                             'cost_source', 'token_source')})
    return record


def append_results(jobs_dir, record):
    with open(Path(jobs_dir) / 'results.jsonl', 'a') as stream:
        stream.write(json.dumps(record) + '\n')
    path = Path(jobs_dir) / 'results.csv'
    new = not path.exists()
    with open(path, 'a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction='ignore')
        if new:
            writer.writeheader()
        writer.writerow(dict(record, rewards=json.dumps(record['rewards']) if record['rewards'] is not None else ''))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env-file', type=Path, required=True, help='researchboost.env (asset and scratch roots)')
    parser.add_argument('--secrets-env-file', type=Path, help='API keys and endpoints for the agents (never logged)')
    parser.add_argument('--trial', action='append', default=[], help='task:agent[:model]; repeatable, run in order')
    parser.add_argument('--trials-file', type=Path, help='one task:agent[:model] per line (# comments)')
    parser.add_argument('--agent-import-path', action='append', default=[], metavar='NAME=module:Class',
                        help='alias for a custom agent; repeatable')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='smoke preparation (quick check only; not a score)')
    mode.add_argument('--full', dest='smoke', action='store_false', help='full preparation (default)')
    parser.add_argument('--agent-timeout-min', type=float, help="agent budget in minutes instead of the task's")
    parser.add_argument('--test-world-size', type=int, choices=[2], help='test-only world size (not a score)')
    parser.add_argument('--trust-pack', action='store_true',
                        help='test-only: skip re-recording the reference against a matching pack (llava)')
    parser.add_argument('--harness', choices=HARNESS_MODES, default='rba',
                        help="the bench's agent harness for the agents that have it (default %(default)s)")
    parser.add_argument('--api-pause-max-min', type=float, default=API_PAUSE_MAX_MIN,
                        help='harness agents: at most this many minutes of transient API errors are not counted '
                             'against the budget (default %(default)s; 0: off)')
    parser.add_argument('--gpu-ids', help='comma-separated host GPU ids for the trial container, e.g. 0,1')
    parser.add_argument('--cpus', default='none',
                        help='with --gpu-ids: none, auto (an equal share of the GPUs\' NUMA-node CPUs) or a CPU list')
    parser.add_argument('--extra-docker-compose', type=Path, action='append', default=[],
                        help='run-level Compose override (proxy, build cache, ...); {task} in the path is replaced by '
                             'the task name; repeatable')
    parser.add_argument('--jobs-dir', type=Path, default=Path('jobs'))
    parser.add_argument('--job-prefix', default='rbb')
    parser.add_argument('--summary', type=Path, help='default: <jobs dir>/summary.txt')
    parser.add_argument('--prices', type=Path, default=PRICES, help='USD per 1M tokens per model (default %(default)s)')
    parser.add_argument('--harbor', default='harbor', help='Harbor executable')
    parser.add_argument('--require-file', type=Path, help='start a trial only while this file exists')
    parser.add_argument('--no-stable-snapshots', action='store_true',
                        help='disable periodic root-only stable snapshots inside the trial container')
    parser.add_argument('--auto-rollback', default='auto', choices=('auto', 'fallback', 'stable', 'off'),
                        help='automatic correctness rollback policy during final verification (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true', help='print the Harbor commands only')
    parser.add_argument('harbor_args', nargs='*', help='after --: extra arguments for every harbor run')
    args = parser.parse_args(argv)
    aliases = {}
    for item in args.agent_import_path:
        name, sep, path = item.partition('=')
        if not sep or ':' not in path:
            parser.error('--agent-import-path wants NAME=module.path:ClassName, got %r' % item)
        aliases[name] = path
    specs = list(args.trial)
    if args.trials_file:
        specs += [line.split('#')[0].strip() for line in args.trials_file.read_text().splitlines()]
    try:
        args.trials = [parse_trial(spec, aliases) for spec in specs if spec]
    except ValueError as error:
        parser.error(str(error))
    if not args.trials:
        parser.error('no trials given')
    assigned = os.environ.get('SLOTD_GPUS')
    if assigned and os.environ.get('SLOTD_SLOT_MODE') == 'OVERSUB':
        parser.error('shared slotd jobs must use infra/oversub/oversub_run.py')
    if assigned and args.gpu_ids and args.gpu_ids.replace(' ', '') != assigned:
        parser.error('--gpu-ids must match the assigned slot')
    raw_gpus = args.gpu_ids or os.environ.get('SLOTD_GPUS') or ''
    args.gpu_ids = [g.strip() for g in raw_gpus.split(',') if g.strip()] if raw_gpus else []
    if len(set(args.gpu_ids)) != len(args.gpu_ids) or any(not g.isdecimal() for g in args.gpu_ids):
        parser.error('--gpu-ids must list distinct non-negative GPU indices')
    for trial in args.trials:
        native_world = task_world_size(trial['task'])
        if args.test_world_size and args.test_world_size != native_world:
            parser.error('--test-world-size %d is not supported by %s (runs on %d GPUs only)'
                         % (args.test_world_size, trial['task'], native_world))
        if args.trust_pack and trial['task'] != 'llava':
            parser.error('--trust-pack is only supported by llava (got %s)' % trial['task'])
        world = trial_world(args, trial)[0]
        if args.gpu_ids and len(args.gpu_ids) != world:
            parser.error('--gpu-ids names %d GPUs, trial %s:%s needs %d'
                         % (len(args.gpu_ids), trial['task'], trial['label'], world))
    if args.test_world_size and not args.gpu_ids:
        parser.error('--test-world-size needs --gpu-ids (which GPUs the container gets)')
    if args.cpus != 'none' and not args.gpu_ids:
        parser.error('--cpus needs --gpu-ids (the CPUs are pinned in the same Compose override)')
    if args.cpus not in ('none', 'auto'):
        try:
            args.cpus = format_cpulist(c for a, b in parse_cpulist(args.cpus) for c in range(a, b + 1))
        except ValueError:
            parser.error('--cpus: none, auto or a CPU list such as 0-23,96-119')
    if not args.env_file.is_file():
        parser.error('env file not found: %s' % args.env_file)
    fixed = sorted(set(RUNNER_VARIABLES) & set(parse_env_file(args.env_file)))
    if fixed:
        parser.error('%s sets %s; this script sets them itself (--smoke, --test-world-size, --trust-pack)'
                     % (args.env_file, ', '.join(fixed)))
    args.env_file = args.env_file.resolve()
    args.extra_docker_compose = [path.resolve() for path in args.extra_docker_compose]
    if assigned and os.environ.get('SLOTD_COMPOSE'):
        placement = Path(os.environ['SLOTD_COMPOSE']).resolve()
        if placement not in args.extra_docker_compose:
            args.extra_docker_compose.insert(0, placement)
    if args.agent_timeout_min is not None and args.agent_timeout_min <= 0:
        parser.error('--agent-timeout-min must be positive')
    if args.api_pause_max_min < 0:
        parser.error('--api-pause-max-min cannot be negative')
    args.jobs_dir = args.jobs_dir.resolve()
    args.summary = args.summary or args.jobs_dir / 'summary.txt'
    return args


def main(argv=None):
    args = parse_args(argv)
    secrets = {}
    if args.secrets_env_file:
        secrets = parse_env_file(args.secrets_env_file)       # values are never printed
    secret_values = sorted({v for v in secrets.values() if len(v) >= MIN_SECRET_LENGTH}, key=len, reverse=True)
    env = dict(os.environ, **secrets)
    for name in RUNNER_VARIABLES:
        env.pop(name, None)
    if args.smoke:
        env['RESEARCHBOOST_SMOKE'] = '1'
    if args.trust_pack:
        env['RESEARCHBOOST_PREP_TRUST_PACK'] = '1'
    # Custom agents (e.g. agents/<name>.py) import from the repository root.
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(ROOT), env.get('PYTHONPATH')]))
    env.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    args.jobs_dir.mkdir(parents=True, exist_ok=True)
    raw_cpus = (os.environ.get('SLOTD_CPUS') or '') if args.cpus == 'auto' else ''
    if args.cpus == 'auto':
        cpuset = raw_cpus.strip() or gpu_cpuset(args.gpu_ids, host_gpu_cpulists())
        if cpuset and hasattr(os, 'sched_getaffinity') and not args.dry_run:
            try:
                allowed = set(os.sched_getaffinity(0))
                picked = [c for a, b in parse_cpulist(cpuset) for c in range(a, b + 1) if c in allowed]
                if picked:
                    cpuset = format_cpulist(picked)
            except (OSError, ValueError):
                pass
    elif args.cpus == 'none':
        cpuset = None
    else:
        cpuset = args.cpus
    if cpuset:
        print('CPUs of GPUs %s: %s' % (','.join(args.gpu_ids), cpuset), flush=True)
    # Harbor loads the env file over the process environment (python-dotenv, override=True).
    scratch_root = (parse_env_file(args.env_file).get('RESEARCHBOOST_SCRATCH_ROOT')
                    or env.get('RESEARCHBOOST_SCRATCH_ROOT'))
    prices = load_prices(args.prices)
    failures = 0
    with open(args.jobs_dir / '.run_trials.lock', 'w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit('another run_trials.py is running with jobs dir %s (one trial per host at a time)'
                     % args.jobs_dir)
        for trial in args.trials:
            if args.require_file and not args.require_file.exists():
                print('%s is missing: not starting further trials' % args.require_file, flush=True)
                return 3
            prefix = '%s-%s-%s' % (args.job_prefix, trial['task'],
                                   re.sub(r'[^a-z0-9]+', '-', trial['label'].lower()).strip('-'))
            job = (claim_job_name(prefix) if not args.dry_run
                   else '%s-%s' % (prefix, datetime.now().strftime('%m%d-%H%M%S')))
            scratch = gpu_scratch(scratch_root, args.gpu_ids, trial['task']) if args.gpu_ids and scratch_root else None
            override = (gpu_override(args.jobs_dir / ('%s.gpus.yaml' % job), args.gpu_ids, cpuset, scratch)
                        if args.gpu_ids else None)
            # Pass policy into the verifier's container, not just Harbor's host process.
            if args.auto_rollback != 'auto':
                override = override or args.jobs_dir / ('%s.policy.yaml' % job)
                if not args.gpu_ids:
                    override.write_text('services:\n  main:\n')
                with override.open('a') as out:
                    out.write('    environment:\n      RESEARCHBOOST_AUTO_ROLLBACK: "%s"\n' % args.auto_rollback)
            command = harbor_command(args, trial, job, override)
            world, test = trial_world(args, trial)
            trial_env = dict(env, RESEARCHBOOST_AUTO_ROLLBACK=args.auto_rollback)
            if test:
                trial_env['RESEARCHBOOST_TEST_WORLD_SIZE'] = str(world)
            if args.dry_run:
                print(shlex.join(command))
                continue
            log_path = args.jobs_dir / ('%s.log' % job)
            print('%s starting %s: %s' % (datetime.now().strftime('%F %T'), job, shlex.join(command)), flush=True)
            with open(log_path, 'w') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=trial_env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, errors='replace')
                stop, notes = threading.Event(), []
                watcher = threading.Thread(target=watch_main_container, daemon=True,
                                           args=(args.jobs_dir / job, process, stop, notes))
                watcher.start()
                snap_thread = None
                if not args.no_stable_snapshots and not args.smoke:
                    snap_thread = threading.Thread(target=watch_stable_snapshots, daemon=True,
                                                   args=(args.jobs_dir / job, trial['task'], stop))
                    snap_thread.start()
                for line in process.stdout:
                    log.write(redact(line, secret_values))
                    log.flush()
                returncode = process.wait()
                stop.set()
                watcher.join()
                if snap_thread is not None:
                    snap_thread.join(timeout=5)
            result = trial_summary(args.jobs_dir / job)
            if notes:
                result['exception'] = '%s (%s)' % (result['exception'] or 'stopped', '; '.join(notes))
            result['redacted'] = len(redact_tree(args.jobs_dir / job, secret_values))
            leaked = forbidden_files(args.jobs_dir / job)
            if leaked:
                result['exception'] = '%s; CREDENTIAL FILE IN THE JOB DIR: %s' % (result['exception'] or '-',
                                                                                 ', '.join(leaked))
                print('ERROR: %d credential file(s) in the job directory, remove them and rotate the login: %s'
                      % (len(leaked), ', '.join(leaked)), file=sys.stderr, flush=True)
            result['exception'] = completion_error(args, trial, result)
            if returncode or result['exception']:
                failures += 1
            result['usage'] = usage_summary(result, trial['model'], prices)
            line = summary_line(job, trial, args, result, returncode)
            with open(args.summary, 'a') as summary:
                summary.write(line + '\n')
            append_results(args.jobs_dir, result_record(job, trial, args, result, returncode))
            print(line, flush=True)
    return 4 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
