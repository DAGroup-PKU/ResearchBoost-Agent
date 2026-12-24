#!/usr/bin/env python3
"""slotd: a per-host GPU slot service.

The host is cut into fixed slots from its own topology (sysfs + nvidia-smi): each NUMA node's GPUs form a slot that
gets that node's cores minus a few reserved ones and that node's memory (cpuset.cpus + cpuset.mems); smaller slots
split a node's GPUs and cores evenly; one slot holds the whole host. The reserved cores form the host slice, where
slotd itself, host-side jobs (gpus = 0) and nothing else run. A job asks for a number of GPUs; slotd queues it,
places it on a slot by a fixed rule, starts it through a detached runner (runner.py) that puts it into the slot's
cgroups, and records what happened. Jobs keep running when slotd restarts; slotd adopts them again.

Rules (all decisions are logged as events, with the reason):
  order      priority (higher first), then submission order; a retried job keeps its place
  placement  among the free slots of the requested size, the one that leaves the fewest free GPUs on its NUMA
             node(s) (best fit), then the one that leaves the most whole larger slots free (4-GPU, then 2-GPU:
             disjoint slots that still fit in the free GPUs), then an aligned slot before an offset pair, then the
             lowest GPU index
  offset pairs  with offset_pairs, a NUMA node's 4 GPUs give three 2-GPU slots: the aligned g0-1, g2-3 and the offset
             g1-2 (CPUs = the two GPUs' 1-GPU shares, the node's memory); never a pair across two nodes
  free       a slot is free when none of its GPUs is held by a running job, drained, or used by a process outside
             slotd, and every one of its GPUs has been idle (no process, 0% util, < gpu_idle_mib) for the job's
             idle watch (timing jobs: timing_idle_watch_s)
  no overtaking  every ready queued job that cannot start holds the slot it will get (the one of its size with
             the fewest busy GPUs); later jobs may only use other GPUs; an exclusive job first in line stops all
             starts
  exclusive  runs only when no other slotd job runs, and nothing starts while it runs
  audit      every GPU process must sit in the cgroup of the slot that holds its GPU: others are reported (foreign
             on a free GPU, escaped on a held one); every container labelled with a job must see exactly its slot's
             CPUs and memory nodes, otherwise the job is stopped (strict_placement)

API (JSON over HTTP, 127.0.0.1 only; slotctl is the client): see Handler below.
"""
import argparse
import glob
import hashlib
import html
import json
import os
import re
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
DEFAULTS = {
    'state_dir': '/var/lib/slotd',
    'listen': '127.0.0.1:18950',
    'reserve_cores_per_node': 2,          # physical cores (with their hyperthreads) per node kept for the host
    'slot_sizes': [1, 2, 4, 8],
    # 2-GPU slots on two adjacent GPUs of one NUMA node that straddle its aligned pairs (g1-2 and g5-6 on a
    # 4+4-GPU host), with the union of the two GPUs' 1-GPU CPU shares and that node's memory; never across nodes
    # (11-22, the user: same CPU socket allowed, cross-socket not). Lets a 2-GPU job use g5-6 while 1-GPU jobs hold
    # g4 and g7.
    'offset_pairs': True,
    'validated_sizes': [4],               # slot sizes whose timing isolation was measured (11-20: 4+4 on one host)
    'cgroup_prefix': 'slotd_',
    'idle_watch_s': 30,
    'timing_idle_watch_s': 120,
    'gpu_idle_mib': 1024,
    'host_concurrency': 2,                # host-side jobs (gpus = 0) at a time
    'default_timeout_s': 48 * 3600,
    'kill_grace_s': 60,
    'tick_s': 3,
    'telemetry_s': 5,
    'python': sys.executable,
    'archive_default': None,              # where finished jobs are archived when the spec names no 'archive'
    'archivers': {},                      # scheme -> argv template ({file}, {dest}), e.g. "oss": ["ossutil", "cp",
                                          # "-f", "{file}", "{dest}/"]; a plain absolute path needs none
    'hash_max_bytes': 2 << 30,            # manifest sha256 for files up to this size (bigger: size and mtime only)
    'confine_host': False,                # move every user process of the root cpuset into the host slice
    'confine_cgroups': [],                # cpuset subtrees (e.g. "docker/buildx": image builds) held to the host CPUs
    # processes confine_host leaves alone: dockerd checks a container's CPU quota against the CPUs it may use itself
    # (a 92-CPU trial is refused from an 8-CPU dockerd), kubelet reports node capacity
    'confine_exclude': ['dockerd', 'kubelet'],
    # run on a job's GPUs when it ends, before the slot is handed on: Nsight Compute locks the clocks to base while it
    # profiles, and when it is killed mid-run they stay locked (~10% slower; nvidia-smi -rgc does not undo it).
    # Skipped when the program is missing.
    'clock_reset': ['/usr/local/cuda/bin/ncu', '--clock-control', 'reset'],
    # a job that exits with this code after writing <job dir>/suspend.json (state "suspended", this attempt) ends
    # SUSPENDED: terminal, no retry, slot freed, archived as usual; a person resumes it later with a new job
        'suspend_exit': 76,
    'oversub_max_jobs_per_half': 4,
    # ---- container / cgroup-v2 / pod mode (every key below off by default on cgroup-v1 bare-metal hosts) ----
    # 'none': slotd creates and writes no cgroup. Containers get the slot's CPUs and memory nodes from docker
    # (--cpuset-cpus/--cpuset-mems; a Compose override gets cpuset), a host command gets the slot's CPUs as its CPU
    # affinity (inherited by its children; no memory-node binding). 'v1': cgroup v1 cpusets.
    'cgroup_mode': 'v1',
    'gpus_allowed': None,                 # GPU indices slotd may use (slots are cut from these only); None = all
    # 'held': only GPUs our running jobs hold are watched (another process there = intruder); the others belong to the
    # host's keepalive until a job takes them, so their use does not block them and there is no idle watch.
    # 'smi': every GPU's utilisation / memory / processes decide.
    'gpu_watch': 'smi',
    'gpu_hold': None,                     # taking GPUs from a keepalive and giving them back: gpuhold.py's docstring
    'gpu_events': None,                   # JSON lines of every take / give-back (default <state_dir>/gpu-events.jsonl)
    # False: a job's command gets only PATH, HOME, LANG and its spec's env, nothing of the environment slotd runs in
    # True: it inherits slotd's environment.
    'job_env_inherit': True,
}
PF_KTHREAD = 0x00200000
SECRET_RE = re.compile(r'KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH', re.I)
TERMINAL = ('SUCCEEDED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'LOST', 'SUSPENDED')
CPUSET = Path('/sys/fs/cgroup/cpuset')
CPUACCT = Path('/sys/fs/cgroup/cpu,cpuacct')
FORBIDDEN_DOCKER = ('--cpuset-cpus', '--cpuset-mems', '--cgroup-parent', '--gpus', '--cpus', '--cpu-quota',
                    '--cpu-period', '--privileged', '--name', '--detach', '-d', '--rm', '--runtime', '--pid',
                    '--label', '-l', '--label-file')


# ------------------------------------------------------------------------------------------------------ utilities
def now():
    return time.time()


def stamp(t):
    return time.strftime('%m-%d %H:%M:%S', time.localtime(t)) if t else ''


def read(path):
    return Path(path).read_text().strip()


def parse_cpulist(text):
    out = set()
    for part in text.strip().split(','):
        if part:
            a, _, b = part.partition('-')
            out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def fmt_cpulist(cpus):
    runs = []
    for c in sorted(set(cpus)):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return ','.join('%d-%d' % (a, b) if a != b else '%d' % a for a, b in runs)


def gpu_name(ids):
    ids = sorted(ids)
    if len(ids) == 1:
        return 'g%d' % ids[0]
    if ids == list(range(ids[0], ids[-1] + 1)):
        return 'g%d-%d' % (ids[0], ids[-1])
    return 'g' + '.'.join(map(str, ids))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run(argv, timeout=30):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def proc_starttime(pid):
    """Field 22 of /proc/<pid>/stat (clock ticks after boot), None if gone or a zombie."""
    try:
        text = Path('/proc/%d/stat' % pid).read_text()
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return None
    fields = text[text.rindex(')') + 2:].split()
    if fields[0] == 'Z':
        return None
    return fields[19]


def proc_cpuset(pid):
    v2_fallback = None
    try:
        for line in Path('/proc/%d/cgroup' % pid).read_text().splitlines():
            _, ctrl, path = line.split(':', 2)
            if 'cpuset' in ctrl.split(','):
                return path
            if ctrl == '':
                v2_fallback = path
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return None
    return v2_fallback


PF_EXITING = 0x00000004


def proc_exiting(pid):
    """True if the process is gone, a zombie/dying, or inside exit(): its cgroup no longer says whose it was (11-21:
    every job end showed its own exiting processes, still listed by nvidia-smi, as 'intruder' in cpuset / or ?;
    11-22: cgroup v1 moves a task to the root cpuset in exit() before it is a zombie, so the state alone missed short
    python commands of Harbor trials ending)."""
    try:
        stat = Path('/proc/%d/stat' % pid).read_text()
        f = stat[stat.rindex(')') + 2:].split()
        return f[0] in ('Z', 'X', 'x') or bool(int(f[6]) & PF_EXITING)
    except (OSError, ValueError, IndexError):
        return True


def proc_desc(pid):
    """'name<-parent name' of a process (for the record of outside GPU use; no command line, it can hold secrets)."""
    def comm(p):
        try:
            return Path('/proc/%d/comm' % p).read_text().strip()
        except (FileNotFoundError, ProcessLookupError, OSError):
            return '?'
    try:
        ppid = int(Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()[1])
    except (FileNotFoundError, ProcessLookupError, OSError, ValueError, IndexError):
        ppid = 0
    return '%s<-%s' % (comm(pid), comm(ppid) if ppid else '?')


def proc_view(pid):
    view = {}
    try:
        for line in Path('/proc/%d/status' % pid).read_text().splitlines():
            if line.startswith(('Cpus_allowed_list', 'Mems_allowed_list')):
                k, v = line.split(':', 1)
                view[k] = v.strip()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return view


# ------------------------------------------------------------------------------------------------------- topology
class Slot:
    def __init__(self, name, gpus, cpus, mems, validated, aligned=True):
        self.name, self.gpus, self.cpus, self.mems, self.validated = name, gpus, cpus, mems, validated
        self.aligned = aligned        # False: an offset pair (offset_pairs), straddling two aligned slots

    @property
    def size(self):
        return len(self.gpus)

    def to_json(self):
        return {'name': self.name, 'gpus': self.gpus, 'cpus': fmt_cpulist(self.cpus), 'mems': fmt_cpulist(self.mems),
                'ncpus': len(self.cpus), 'validated': self.validated, 'aligned': self.aligned}


class Topology:
    """GPUs, NUMA nodes and physical cores of this host, and the slots cut from them (deterministic)."""

    def __init__(self, cfg):
        self.nodes = {}
        for p in sorted(glob.glob('/sys/devices/system/node/node[0-9]*'), key=lambda p: int(p.rsplit('node', 1)[1])):
            self.nodes[int(p.rsplit('node', 1)[1])] = parse_cpulist(read(p + '/cpulist'))
        q = run(['nvidia-smi', '--query-gpu=index,pci.bus_id,uuid', '--format=csv,noheader'])
        if q.returncode:
            raise SystemExit('nvidia-smi failed: %s' % q.stderr)
        self.gpus = []            # {index, bus, uuid, node}
        for line in q.stdout.strip().splitlines():
            index, bus, uuid = [x.strip() for x in line.split(',')]
            sysbus = bus.lower()[-12:]
            node = int(read('/sys/bus/pci/devices/%s/numa_node' % sysbus))
            self.gpus.append({'index': int(index), 'bus': bus.upper(), 'uuid': uuid, 'node': max(node, 0)})
        self.gpus.sort(key=lambda g: g['index'])
        if cfg.get('gpus_allowed') is not None:       # pod mode: the other GPUs are someone else's; never seen
            self.gpus = [g for g in self.gpus if g['index'] in set(cfg['gpus_allowed'])]
            if not self.gpus:
                raise SystemExit('gpus_allowed %s: none of these GPUs is here' % cfg['gpus_allowed'])
        self.bus_to_index = {g['bus'][-12:]: g['index'] for g in self.gpus}
        self.cores = {}           # node -> [tuple(hyperthreads of one physical core)], by first CPU
        for n, cpus in self.nodes.items():
            seen, cores = set(), []
            for c in cpus:
                if c in seen:
                    continue
                sib = [x for x in parse_cpulist(read('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list' % c))
                       if x in cpus]
                seen.update(sib)
                cores.append(tuple(sib))
            self.cores[n] = sorted(cores, key=min)
        r = cfg['reserve_cores_per_node']
        self.reserved = sorted(c for n in self.nodes for core in self.cores[n][:r] for c in core)
        self.slots = []
        gpu_nodes = sorted({g['node'] for g in self.gpus})
        sizes = sorted(cfg['slot_sizes'])
        for n in gpu_nodes:
            ng = [g['index'] for g in self.gpus if g['node'] == n]
            avail = self.cores[n][r:]
            G, C = len(ng), len(avail)
            for size in sizes:
                if size > G or G % size:
                    continue
                for i in range(G // size):
                    lo, hi = (i * size * C) // G, ((i + 1) * size * C) // G
                    cpus = sorted(c for core in avail[lo:hi] for c in core)
                    ids = ng[i * size:(i + 1) * size]
                    self.slots.append(Slot(gpu_name(ids), ids, cpus, [n], size in cfg['validated_sizes']))
            if cfg.get('offset_pairs') and 2 in sizes and G >= 4 and G % 2 == 0:
                # GPUs k, k+1 for odd k (1-2 of 0-3): the cores of their two 1-GPU shares, which are adjacent
                for k in range(1, G - 1, 2):
                    lo, hi = (k * C) // G, ((k + 2) * C) // G
                    cpus = sorted(c for core in avail[lo:hi] for c in core)
                    ids = ng[k:k + 2]
                    self.slots.append(Slot(gpu_name(ids), ids, cpus, [n], 2 in cfg['validated_sizes'], aligned=False))
        all_ids = [g['index'] for g in self.gpus]
        if len(gpu_nodes) > 1 and len(all_ids) in sizes:
            cpus = sorted(c for n in gpu_nodes for core in self.cores[n][r:] for c in core)
            self.slots.append(Slot(gpu_name(all_ids), all_ids, cpus, gpu_nodes, len(all_ids) in cfg['validated_sizes']))
        self.slots.sort(key=lambda s: (s.size, s.gpus[0]))
        self.by_name = {s.name: s for s in self.slots}
        self.host_mems = sorted(self.nodes)
        self.gpu_node = {g['index']: g['node'] for g in self.gpus}

    def slot_gpus(self, name):
        """The GPUs of a slot by name; also for a name no longer cut (a job started on an offset pair before
        offset_pairs was turned off keeps its GPUs held: g1-2 -> [1, 2], g1.3 -> [1, 3])."""
        if name in self.by_name:
            return self.by_name[name].gpus
        m = re.fullmatch(r'g(\d+)(?:-(\d+))?', name or '')
        if m:
            return list(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
        m = re.fullmatch(r'g(\d+(?:\.\d+)+)', name or '')
        if m:
            return [int(x) for x in m.group(1).split('.')]
        raise KeyError(name)

    def capacity(self, free, size):
        """How many disjoint slots of this size fit in the set of GPUs `free` (exhaustive; at most 8 GPUs)."""
        fits = [set(s.gpus) for s in self.slots if s.size == size and set(s.gpus) <= free]

        def best(i, used):
            if i == len(fits):
                return 0
            take = 1 + best(i + 1, used | fits[i]) if not fits[i] & used else 0
            return max(take, best(i + 1, used))
        return best(0, frozenset()) if fits else 0

    def to_json(self):
        return {'nodes': {n: fmt_cpulist(c) for n, c in self.nodes.items()},
                'gpus': self.gpus, 'reserved_cpus': fmt_cpulist(self.reserved),
                'host_mems': fmt_cpulist(self.host_mems), 'slots': [s.to_json() for s in self.slots]}


# -------------------------------------------------------------------------------------------------------- cgroups
def ensure_cpuset(name, cpus, mems):
    """Create /sys/fs/cgroup/cpuset/<name> with exactly these cpus/mems (and the cpu,cpuacct group for accounting)."""
    d = CPUSET / name
    d.mkdir(exist_ok=True)
    want_c, want_m = fmt_cpulist(cpus), fmt_cpulist(mems)
    cur_c, cur_m = read(d / 'cpuset.cpus'), read(d / 'cpuset.mems')
    if cur_c != want_c:
        (d / 'cpuset.cpus').write_text(want_c)
    if cur_m != want_m:
        (d / 'cpuset.mems').write_text(want_m)
    if read(d / 'cpuset.cpus') != want_c or read(d / 'cpuset.mems') != want_m:
        raise SystemExit('%s reads back cpus=%s mems=%s, wanted %s / %s'
                         % (d, read(d / 'cpuset.cpus'), read(d / 'cpuset.mems'), want_c, want_m))
    (CPUACCT / name).mkdir(exist_ok=True)


def join_cgroups(pid, name):
    for root in (CPUSET, CPUACCT):
        (root / name / 'cgroup.procs').write_text(str(pid))


def cgroup_usage_ns(name):
    try:
        return int(read(CPUACCT / name / 'cpuacct.usage'))
    except (FileNotFoundError, ValueError):
        return None


def cpu_times():
    """{cpu: (busy, total)} jiffies from /proc/stat."""
    out = {}
    for line in Path('/proc/stat').read_text().splitlines():
        if line.startswith('cpu') and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            busy = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]
            out[int(f[0][3:])] = (busy, busy + v[3] + v[4])
    return out


# ---------------------------------------------------------------------------------------------------------- state
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE, name TEXT, spec TEXT, state TEXT, priority INTEGER,
  gpus INTEGER, submitted REAL, not_before REAL, attempt INTEGER DEFAULT 0, slot TEXT, started REAL, ended REAL,
  exit_code INTEGER, reason TEXT, runner_pid INTEGER, runner_start TEXT, wait_reason TEXT,
  cancel_requested INTEGER DEFAULT 0, flags TEXT DEFAULT '', archive_state TEXT DEFAULT '', archive_dest TEXT,
  archive_url TEXT, archive_msg TEXT);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, job INTEGER, kind TEXT, msg TEXT);
CREATE TABLE IF NOT EXISTS drained (slot TEXT PRIMARY KEY, ts REAL, note TEXT);
CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT);
"""



def job_slot_mode(spec):
    if isinstance(spec, str):
        spec = json.loads(spec)
    return 'OVERSUB' if (spec or {}).get('slot_mode') == 'OVERSUB' else 'EXCLUSIVE'


def job_broker_socket(spec):
    """Identify a shared broker from launcher argv or a trusted wrapper's environment."""
    if isinstance(spec, str):
        spec = json.loads(spec)
    args = spec.get('cmd', [])
    paths = set()
    for i, arg in enumerate(args):
        if arg == '--':
            break
        if arg == '--broker-socket':
            paths.add(args[i + 1] if i + 1 < len(args) else '')
        elif arg.startswith('--broker-socket='):
            paths.add(arg.split('=', 1)[1])
    declared = spec.get('env', {}).get('RBB_HOST_LEASE_SOCK')
    if declared:
        paths.add(declared)
    if not paths or not all(os.path.isabs(p) for p in paths):
        return None
    resolved = {os.path.realpath(p) for p in paths}
    return resolved.pop() if len(resolved) == 1 else None


def job_oversub_gpus(spec):
    if isinstance(spec, str):
        spec = json.loads(spec)
    return int((spec or {}).get('oversub_gpus') or (spec or {}).get('gpus') or 0)


def job_oversub_max(spec):
    if isinstance(spec, str):
        spec = json.loads(spec)
    return int((spec or {}).get('oversub_max') or 2)


class SpecError(Exception):
    pass


class Daemon:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dir = Path(cfg['state_dir'])
        (self.state_dir / 'jobs').mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.state_dir / 'state.db', check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript(SCHEMA)
        self.topo = Topology(cfg)
        self.pfx = cfg['cgroup_prefix']
        self.started_at = now()
        self.gpu_last_busy = {g['index']: self.started_at for g in self.topo.gpus}   # watch starts at boot
        self.gpu_was_busy = set()     # GPUs busy at the previous sample
        self.gpu_sample = {}         # index -> {util, mem}
        self.gpu_procs = []          # [{pid, gpu, mib, cgroup}]
        self.foreign = {}            # gpu -> [proc] used by processes outside the slot that holds it (or no slot)
        self.procs = {}              # runner pid -> Popen (runners started by this daemon instance)
        self.verified = set()        # (job, attempt, container id) whose placement was checked
        self.reported = set()        # (kind, key) events reported once
        self.last_wait = {}          # job -> last wait reason logged (idle countdown folded)
        self.archive_q = []          # job ids to archive (archive_worker)
        self.version = hashlib.sha256(b''.join((HERE / f).read_bytes() for f in ('slotd.py', 'runner.py'))).hexdigest()[:12]
        self.cpu_prev = None
        self.telemetry_prev = {}
        self.last_telemetry = 0
        self.stop = threading.Event()

    # ------------------------------------------------------------------ events and rows
    def event(self, job, kind, msg):
        with self.lock:
            self.db.execute('INSERT INTO events (ts, job, kind, msg) VALUES (?,?,?,?)', (now(), job, kind, msg))
        line = '%s %s %s %s' % (stamp(now()), 'j%d' % job if job else '-', kind, msg)
        print(line, flush=True)

    def job(self, jid):
        return self.db.execute('SELECT * FROM jobs WHERE id=?', (jid,)).fetchone()

    def update(self, jid, **kw):
        cols = ', '.join('%s=?' % k for k in kw)
        self.db.execute('UPDATE jobs SET %s WHERE id=?' % cols, (*kw.values(), jid))

    def job_dir(self, jid):
        return self.state_dir / 'jobs' / ('j%05d' % jid)

    def attempt_dir(self, row):
        return self.job_dir(row['id']) / ('a%d' % row['attempt'])

    # ------------------------------------------------------------------ setup
    def setup_cgroups(self):
        if self.cfg.get('cgroup_mode') == 'none':
            self.event(None, 'boot', 'slotd %s up (pid %d); cgroup_mode none (docker --cpuset-*, host commands by CPU '
                       'affinity); GPUs %s; slots %s' % (
                           self.version, os.getpid(), ','.join(str(g['index']) for g in self.topo.gpus),
                           ' '.join('%s[cpus %s mems %s]' % (s.name, fmt_cpulist(s.cpus), fmt_cpulist(s.mems))
                                    for s in self.topo.slots)))
            return
        if not (CPUSET / 'cpuset.cpus').exists():
            raise SystemExit('no cgroup v1 cpuset hierarchy at %s' % CPUSET)
        ensure_cpuset(self.pfx + 'host', self.topo.reserved, self.topo.host_mems)
        for s in self.topo.slots:
            ensure_cpuset(self.pfx + s.name, s.cpus, s.mems)
        join_cgroups(os.getpid(), self.pfx + 'host')
        self.event(None, 'boot', 'slotd %s up (pid %d); reserved CPUs %s; slots %s' % (
            self.version, os.getpid(), fmt_cpulist(self.topo.reserved),
            ' '.join('%s[cpus %s mems %s]' % (s.name, fmt_cpulist(s.cpus), fmt_cpulist(s.mems))
                     for s in self.topo.slots)))

    # ------------------------------------------------------------------ submission
    def validate(self, spec):
        if not isinstance(spec, dict):
            raise SpecError('spec must be a JSON object')
        allowed = {'name', 'gpus', 'image', 'docker_args', 'args', 'cmd', 'env', 'cwd', 'timeout_s', 'idle_watch_s',
                   'timing', 'exclusive', 'priority', 'key', 'after', 'retry', 'labels', 'kill_grace_s',
                   'strict_placement', 'archive', 'outputs', 'slot', 'gang', 'gang_size',
                   'slot_mode', 'class', 'oversub_gpus', 'oversub_max'}
        if 'archive' in spec and not (isinstance(spec['archive'], str) and self.archive_target(spec['archive'])):
            raise SpecError('archive: an absolute path or <scheme>://... with an archiver configured for the scheme '
                            '(configured: %s)' % (', '.join(sorted(self.cfg['archivers'])) or 'none'))
        if 'outputs' in spec and (not isinstance(spec['outputs'], list)
                                  or not all(isinstance(x, str) and x.startswith(('/', '{{')) for x in spec['outputs'])):
            raise SpecError('outputs: a list of absolute paths (tokens such as {{attempt_dir}} allowed)')
        extra = set(spec) - allowed
        if extra:
            raise SpecError('unknown fields: %s' % ', '.join(sorted(extra)))
        if not isinstance(spec.get('name'), str) or not re.fullmatch(r'[A-Za-z0-9_.:/+-]{1,120}', spec['name']):
            raise SpecError('name: 1-120 characters of [A-Za-z0-9_.:/+-]')
        gpus = spec.get('gpus', 0)
        sizes = sorted({s.size for s in self.topo.slots})
        if not isinstance(gpus, int) or (gpus != 0 and gpus not in sizes):
            raise SpecError('gpus must be 0 or one of the slot sizes %s' % sizes)
        if ('image' in spec) == ('cmd' in spec):
            raise SpecError('give exactly one of image (a container job) or cmd (a host command)')
        if 'cmd' in spec and (not isinstance(spec['cmd'], list) or not spec['cmd']
                              or not all(isinstance(x, str) for x in spec['cmd'])):
            raise SpecError('cmd: a non-empty list of strings (argv)')
        for k in ('docker_args', 'args'):
            if k in spec and (not isinstance(spec[k], list) or not all(isinstance(x, str) for x in spec[k])):
                raise SpecError('%s: a list of strings' % k)
        for a in spec.get('docker_args', []):
            flag = a.split('=', 1)[0]
            if flag in FORBIDDEN_DOCKER:
                raise SpecError('docker_args may not set %s: slotd places the container' % flag)
            if 'NVIDIA_VISIBLE_DEVICES' in a:
                raise SpecError('docker_args may not set NVIDIA_VISIBLE_DEVICES')
        if 'env' in spec and (not isinstance(spec['env'], dict)
                              or not all(isinstance(k, str) and isinstance(v, str) for k, v in spec['env'].items())):
            raise SpecError('env: an object of strings')
        if 'slot_mode' in spec and spec['slot_mode'] not in ('EXCLUSIVE', 'OVERSUB'):
            raise SpecError('slot_mode must be EXCLUSIVE or OVERSUB')
        if 'class' in spec and not isinstance(spec['class'], str):
            raise SpecError('class must be a string')
        if 'oversub_gpus' in spec:
            if not isinstance(spec['oversub_gpus'], int) or spec['oversub_gpus'] < 1 or (
                    spec.get('gpus', 0) and spec['oversub_gpus'] > spec.get('gpus', 0)):
                raise SpecError('oversub_gpus must be an integer in 1..gpus')
        if 'oversub_max' in spec:
            if not isinstance(spec['oversub_max'], int) or spec['oversub_max'] < 1 or spec['oversub_max'] > 4:
                raise SpecError('oversub_max must be an integer in 1..4')
        if spec.get('slot_mode') == 'OVERSUB':
            if spec.get('exclusive') or spec.get('class') == 'judge':
                raise SpecError('OVERSUB slot_mode cannot be combined with exclusive or class=judge')
            if not spec.get('gpus', 0):
                raise SpecError('OVERSUB slot_mode requires gpus > 0')
        for k in ('timeout_s', 'idle_watch_s', 'priority', 'kill_grace_s'):
            if k in spec and not isinstance(spec[k], int):
                raise SpecError('%s must be an integer' % k)
        for k in ('timing', 'exclusive', 'strict_placement'):
            if k in spec and not isinstance(spec[k], bool):
                raise SpecError('%s must be true or false' % k)
        if 'after' in spec:
            if not isinstance(spec['after'], list) or not all(isinstance(x, int) for x in spec['after']):
                raise SpecError('after: a list of job ids')
            for x in spec['after']:
                if not self.job(x):
                    raise SpecError('after: no job %d' % x)
        if 'retry' in spec:
            r = spec['retry']
            if (not isinstance(r, dict) or set(r) - {'on_exit', 'max', 'backoff_s'}
                    or not isinstance(r.get('on_exit', []), list) or not isinstance(r.get('max', 1), int)):
                raise SpecError('retry: {"on_exit": [codes], "max": attempts, "backoff_s": seconds}')
        if 'slot' in spec and (spec['slot'] not in self.topo.by_name or self.topo.by_name[spec['slot']].size != gpus):
            raise SpecError('slot: one of the %d-GPU slots %s' % (gpus, [s.name for s in self.topo.slots if s.size == gpus]))
        if 'gang' in spec and (not isinstance(spec['gang'], str) or not spec['gang'] or spec.get('exclusive')
                               or not isinstance(spec.get('gang_size', 1), int)):
            raise SpecError('gang: a non-empty name (not with exclusive); gang_size: the number of members to wait for')
        if spec.get('exclusive') and gpus == 0:
            raise SpecError('exclusive applies to GPU jobs')
        return spec

    def submit(self, spec):
        spec = self.validate(spec)
        with self.lock:
            if spec.get('key'):
                row = self.db.execute('SELECT * FROM jobs WHERE key=?', (spec['key'],)).fetchone()
                if row:
                    return row['id'], True
            cur = self.db.execute(
                'INSERT INTO jobs (key, name, spec, state, priority, gpus, submitted, not_before) VALUES (?,?,?,?,?,?,?,?)',
                (spec.get('key'), spec['name'], json.dumps(spec, sort_keys=True), 'QUEUED', spec.get('priority', 0),
                 spec.get('gpus', 0), now(), 0))
            jid = cur.lastrowid
            self.job_dir(jid).mkdir(parents=True, exist_ok=True)
            write_json(self.job_dir(jid) / 'spec.json', spec)
            self.event(jid, 'submit', '%s: %d GPU%s%s%s' % (
                spec['name'], spec.get('gpus', 0), '' if spec.get('gpus', 0) == 1 else 's',
                ', timing' if spec.get('timing') else '', ', exclusive' if spec.get('exclusive') else ''))
            return jid, False

    def cancel(self, jid):
        with self.lock:
            row = self.job(jid)
            if not row:
                return 'no such job'
            if row['state'] == 'QUEUED':
                self.update(jid, state='CANCELLED', ended=now(), reason='cancelled while queued')
                self.event(jid, 'cancel', 'cancelled while queued')
                return 'cancelled'
            if row['state'] == 'RUNNING':
                self.update(jid, cancel_requested=1)
                self.signal_runner(row, signal.SIGTERM)
                self.event(jid, 'cancel', 'SIGTERM to runner %s' % row['runner_pid'])
                return 'stopping'
            return 'already %s' % row['state']

    def paused(self):
        r = self.db.execute("SELECT v FROM settings WHERE k='paused'").fetchone()
        return bool(r and r['v'] == '1')

    def pause(self, on):
        # No job starts while paused (submissions are still accepted, running jobs go on): to submit a batch that
        # is then placed in one scheduling pass, or for maintenance.
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('paused', ?)", ('1' if on else '0',))
            self.event(None, 'pause' if on else 'resume', 'scheduling %s' % ('paused' if on else 'resumed'))

    def drain(self, name, on, note=''):
        with self.lock:
            if name not in self.topo.by_name:
                return False
            if on:
                self.db.execute('INSERT OR REPLACE INTO drained VALUES (?,?,?)', (name, now(), note))
            else:
                self.db.execute('DELETE FROM drained WHERE slot=?', (name,))
            self.event(None, 'drain' if on else 'undrain', '%s %s' % (name, note))
            return True

    # ------------------------------------------------------------------ observation
    def sample_gpus(self):
        t = now()
        q = run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'])
        a = run(['nvidia-smi', '--query-compute-apps=pid,gpu_bus_id,used_memory', '--format=csv,noheader,nounits'])
        if q.returncode or a.returncode:
            for g in self.gpu_last_busy:
                self.gpu_last_busy[g] = t
            self.gpu_was_busy = set(self.gpu_last_busy)
            self.once('nvidia-smi', 'nvidia-smi', 'nvidia-smi failed; all GPUs treated as busy')
            return
        sample = {}
        for line in q.stdout.strip().splitlines():
            i, u, m = [x.strip() for x in line.split(',')]
            sample[int(i)] = {'util': int(u) if u.isdigit() else 100, 'mem': int(m) if m.isdigit() else 1 << 30}
        procs = []
        for line in a.stdout.strip().splitlines():
            if not line.strip():
                continue
            pid, bus, mib = [x.strip() for x in line.split(',')]
            gpu = self.topo.bus_to_index.get(bus.upper()[-12:])
            if gpu is None or not pid.isdigit():
                continue
            procs.append({'pid': int(pid), 'gpu': gpu, 'mib': int(mib) if mib.isdigit() else 0,
                          'cgroup': proc_cpuset(int(pid))})
        busy = {p['gpu'] for p in procs}
        for g, s in sample.items():
            if g in busy or s['util'] > 0 or s['mem'] >= self.cfg['gpu_idle_mib']:
                self.gpu_last_busy[g] = t
                self.gpu_was_busy.add(g)
            elif g in self.gpu_was_busy:
                # the idle watch counts from the first sample that sees the GPU idle, not from the last busy one (up
                # to a tick earlier; 11-22: a job started 28 s after the GPU was freed, with a 30 s watch)
                self.gpu_last_busy[g] = t
                self.gpu_was_busy.discard(g)
        self.gpu_sample, self.gpu_procs = sample, procs

    def once(self, kind, key, msg, job=None):
        if (kind, key) not in self.reported:
            self.reported.add((kind, key))
            self.event(job, kind, msg)
            return True
        return False

    def add_flag(self, row, flag):
        cur = self.job(row['id'])     # not row['flags']: the row can be from before another flag was added this pass
        flags = set(filter(None, (cur['flags'] or '').split(',')))
        if flag not in flags:
            flags.add(flag)
            self.update(row['id'], flags=','.join(sorted(flags)))

    def holders(self):
        """{gpu: [job row, ...]} for the running jobs (multiple rows when slot_mode=OVERSUB)."""
        out = {}
        for row in self.db.execute("SELECT * FROM jobs WHERE state='RUNNING' AND slot IS NOT NULL AND slot != 'host' ORDER BY id"):
            for g in self.topo.slot_gpus(row['slot']):
                out.setdefault(g, []).append(row)
        return out

    def audit(self, holders):
        """GPU processes must be in the cgroup of the slot that holds their GPU; containers of a job must see its
        slot's CPUs and memory nodes."""
        foreign = {}
        held_only = self.cfg.get('gpu_watch') == 'held'
        for p in self.gpu_procs:
            cg = p['cgroup'] or '?'
            top = cg.strip('/').split('/')[0]
            rows = holders.get(p['gpu']) or []
            if held_only and not rows:
                continue        # the host's keepalive on a GPU no job holds: the job that takes it stops it (gpuhold)
            if rows and any(top == self.pfx + r['slot'] for r in rows):
                continue
            if cg in ('?', '/') and proc_exiting(p['pid']):
                continue
            if rows:
                owners = [r for r in rows if self.belongs(p['pid'], cg, r)]
                if owners:
                    if self.cfg.get('cgroup_mode') != 'none':
                        for row in owners:
                            want_pfx = self.pfx + (row['slot'] or '')
                            if (cg or '').strip('/').split('/')[0] != want_pfx:
                                self.once('escaped', (row['id'], row['attempt'], p['pid'], p['gpu']),
                                          'pid %d (%s) of this job uses GPU %d outside its slot cgroup (cpuset %s)'
                                          % (p['pid'], proc_desc(p['pid']), p['gpu'], cg), row['id'])
                                self.add_flag(row, 'escaped')
                else:
                    for row in rows:
                        self.once('intruder', (row['id'], row['attempt'], p['pid'], p['gpu']),
                                  'pid %d (%s), not of this job, uses its GPU %d (cpuset %s)'
                                  % (p['pid'], proc_desc(p['pid']), p['gpu'], cg), row['id'])
                        self.add_flag(row, 'intruder')
            else:
                foreign.setdefault(p['gpu'], []).append(p)
                if self.once('foreign', (p['pid'], p['gpu']),
                             'pid %d (%s) uses GPU %d outside slotd (cpuset %s): the GPU is unavailable' % (
                                 p['pid'], proc_desc(p['pid']), p['gpu'], cg)):
                    seen_ids = set()
                    for rs in holders.values():
                        for r in rs:
                            if r['id'] not in seen_ids:
                                seen_ids.add(r['id'])
                                self.add_flag(r, 'outside-gpu-use')
        self.foreign = foreign
        # containers of running jobs
        for row in self.db.execute("SELECT * FROM jobs WHERE state='RUNNING'"):
            spec = json.loads(row['spec'])
            slot_mode = job_slot_mode(spec)
            slot = self.topo.by_name.get(row['slot'])
            want_cpus = list(slot.cpus) if slot else list(self.topo.reserved)
            want_c = fmt_cpulist(want_cpus)
            want_m = fmt_cpulist(slot.mems) if slot else fmt_cpulist(self.topo.host_mems)
            r = run(['docker', 'ps', '-q', '--no-trunc', '--filter', 'label=slotd.job=%d' % row['id'],
                     '--filter', 'label=slotd.state_dir=%s' % self.state_dir])
            for cid in r.stdout.split():
                k = (row['id'], row['attempt'], cid)
                if k in self.verified:
                    continue
                pid = run(['docker', 'inspect', '-f', '{{.State.Pid}}', cid]).stdout.strip()
                if not pid.isdigit() or pid == '0':
                    continue
                view = proc_view(int(pid)) or {}
                got_c_raw = view.get('Cpus_allowed_list') or ''
                if slot_mode == 'OVERSUB':
                    try:
                        got_cpus = set(parse_cpulist(got_c_raw)) if got_c_raw else set()
                    except ValueError:
                        got_cpus = set()
                    cpu_ok = bool(got_cpus) and got_cpus <= set(want_cpus)
                else:
                    cpu_ok = (got_c_raw == want_c)
                ok = (cpu_ok and
                      (view.get('Mems_allowed_list') == want_m or self.cfg.get('cgroup_mode') == 'none'))
                self.verified.add(k)
                rec = {'container': cid[:12], 'pid': int(pid), 'view': view, 'cgroup': proc_cpuset(int(pid)),
                       'expected': {'Cpus_allowed_list': want_c, 'Mems_allowed_list': want_m, 'slot_mode': slot_mode},
                       'ok': ok, 'ts': now()}
                d = self.attempt_dir(row)
                with open(d / 'placement.jsonl', 'a') as f:
                    f.write(json.dumps(rec, sort_keys=True) + '\n')
                if ok:
                    self.event(row['id'], 'placement', 'container %s sees CPUs %s, mems %s: as its slot %s'
                               % (cid[:12], got_c_raw or want_c, want_m, row['slot']))
                else:
                    self.event(row['id'], 'placement', 'container %s sees %s, expected CPUs %s mems %s'
                               % (cid[:12], view, want_c, want_m))
                    if spec.get('strict_placement', True) and not row['cancel_requested']:
                        self.update(row['id'], cancel_requested=1, reason='placement')
                        self.signal_runner(row, signal.SIGTERM)
                        self.event(row['id'], 'stop', 'stopping: a container is not placed as its slot')

    def belongs(self, pid, cgroup, row):
        # Is this process the job's: a descendant of its runner, or (it or an ancestor) in a container labelled with
        # the job? Ancestors count because an exiting process already shows cpuset / while its parent is still in
        # the container.
        seen = 0
        while pid > 1 and seen < 64:
            if pid == row['runner_pid']:
                return True
            cg = cgroup if seen == 0 else proc_cpuset(pid)
            if seen and (cg or '').strip('/').split('/')[0] == self.pfx + row['slot']:
                return True        # an ancestor in the job's own slot cgroup (its containers: /slotd_<slot>/<id>)
            m = re.search(r'(?:^|/|-)(?P<cid>[0-9a-f]{64})(?:\.scope)?(?:$|/)', cg or '')
            if m:
                ins = run(['docker', 'inspect', '-f', '{{index .Config.Labels "slotd.job"}} {{index .Config.Labels "slotd.state_dir"}}',
                           m.group('cid')]).stdout.strip().split(None, 1)
                lbl_job = ins[0] if ins else ''
                lbl_dir = ins[1] if len(ins) > 1 else ''
                if lbl_job == str(row['id']) and (not lbl_dir or lbl_dir == str(self.state_dir)):
                    return True
            try:
                stat = Path('/proc/%d/stat' % pid).read_text()
                pid = int(stat[stat.rindex(')') + 2:].split()[1])
            except (OSError, ValueError):
                break
            seen += 1
        return False

    def telemetry(self, holders):
        t = now()
        cur = cpu_times()
        prev, self.cpu_prev = self.cpu_prev, (t, cur)
        if not prev:
            return
        dt = t - prev[0]
        busy = {c: (cur[c][0] - prev[1][c][0]) / max(1, cur[c][1] - prev[1][c][1]) for c in cur if c in prev[1]}
        reserved_busy = sum(busy.get(c, 0) for c in self.topo.reserved)
        for row in self.db.execute("SELECT * FROM jobs WHERE state='RUNNING'"):
            name = self.pfx + (row['slot'] or 'host')
            slot = self.topo.by_name.get(row['slot'])
            cpus = slot.cpus if slot else self.topo.reserved
            slot_busy = sum(busy.get(c, 0) for c in cpus)
            usage = cgroup_usage_ns(name)
            k = (row['id'], row['attempt'])
            own = None
            if usage is not None and k in self.telemetry_prev:
                pu, pt = self.telemetry_prev[k]
                own = max(0.0, (usage - pu) / 1e9 / max(1e-3, t - pt))
            if usage is not None:
                self.telemetry_prev[k] = (usage, t)
            gpus = slot.gpus if slot else []
            line = ','.join([
                '%.0f' % t, '%.2f' % slot_busy, '' if own is None else '%.2f' % own,
                '' if own is None else '%.2f' % max(0.0, slot_busy - own), '%.2f' % reserved_busy,
                ' '.join(str(self.gpu_sample.get(g, {}).get('util', '')) for g in gpus),
                ' '.join(str(self.gpu_sample.get(g, {}).get('mem', '')) for g in gpus)])
            f = self.attempt_dir(row) / 'telemetry.csv'
            new = not f.exists()
            with open(f, 'a') as fh:
                if new:
                    fh.write('ts,slot_busy_cpus,job_cpus,other_cpus_on_slot,reserved_busy_cpus,gpu_util,gpu_mem_mib\n')
                fh.write(line + '\n')
        _ = dt

    def sub_tokens(self, s, jid, attempt, slot_name):
        """{{job}} {{attempt}} {{job_dir}} {{attempt_dir}} {{slot}} {{gpus}} {{cpus}} {{mems}} in spec strings."""
        slot = self.topo.by_name.get(slot_name)
        subs = {'{{job}}': str(jid), '{{attempt}}': str(attempt), '{{job_dir}}': str(self.job_dir(jid)),
                '{{attempt_dir}}': str(self.job_dir(jid) / ('a%d' % attempt)), '{{slot}}': slot_name or '',
                '{{gpus}}': ','.join(map(str, slot.gpus)) if slot else '',
                '{{cpus}}': fmt_cpulist(slot.cpus) if slot else fmt_cpulist(self.topo.reserved),
                '{{mems}}': fmt_cpulist(slot.mems) if slot else fmt_cpulist(self.topo.host_mems)}
        for k, v in subs.items():
            s = s.replace(k, v)
        return s

    # ------------------------------------------------------------------ archive
    def archive_target(self, dest):
        """'path' for an absolute path, the scheme for <scheme>://... with a configured archiver, else None."""
        if dest.startswith('/'):
            return 'path'
        m = re.match(r'([a-z][a-z0-9+.-]*)://', dest)
        return m.group(1) if m and m.group(1) in self.cfg['archivers'] else None

    def request_archive(self, jid, dest=None):
        row = self.job(jid)
        if not row or not row['attempt']:
            return 'nothing to archive (the job never started)'
        if row['state'] not in TERMINAL:
            return 'the job has not ended'
        spec = json.loads(row['spec'])
        dest = dest or spec.get('archive') or self.cfg['archive_default']
        if dest and not self.archive_target(dest):
            return 'no archiver for %s' % dest
        self.update(jid, archive_state='pending', archive_dest=dest, archive_msg=None)
        self.archive_q.append(jid)
        return 'queued' + (' to %s' % dest if dest else ' (manifest only: no destination)')

    def archive_worker(self):
        while not self.stop.is_set():
            with self.lock:
                jid = self.archive_q.pop(0) if self.archive_q else None
            if jid is None:
                self.stop.wait(1)
                continue
            try:
                self.archive(jid)
            except Exception as e:
                with self.lock:
                    self.update(jid, archive_state='failed', archive_msg=repr(e)[:500])
                self.event(jid, 'archive', 'failed: %r' % e)

    def archive(self, jid):
        """Manifest (job, spec with secrets redacted, slot, topology, attempts, placement checks, containers and
        their images, events, every file with its sha256) and, with a destination, a tar.zst of the job directory and
        the job's outputs; both are copied to the destination. Runs in slotd's own cgroup (the host slice), at idle
        I/O priority, so it never competes with the slots."""
        with self.lock:
            row = self.job(jid)
            self.update(jid, archive_state='running')
            events = [dict(e) for e in self.db.execute('SELECT ts, kind, msg FROM events WHERE job=? ORDER BY id',
                                                       (jid,))]
        spec = json.loads(row['spec'])
        jd = self.job_dir(jid)
        out_dir = self.state_dir / 'archive'
        out_dir.mkdir(exist_ok=True)
        host = os.uname().nodename
        base = '%s_j%05d_%s' % (host, jid, re.sub(r'[^A-Za-z0-9_.-]+', '-', row['name'])[:60])
        attempts = []
        for a in sorted(jd.glob('a[0-9]*'), key=lambda p: int(p.name[1:])):
            rec = {'attempt': int(a.name[1:])}
            for f in ('exit', 'runner', 'child'):
                try:
                    rec[f] = json.loads((a / (f + '.json')).read_text())
                except (FileNotFoundError, ValueError):
                    pass
            try:
                L = json.loads((a / 'launch.json').read_text())
                L['env'] = {k: ('<redacted>' if SECRET_RE.search(k) else v) for k, v in L['env'].items()}
                L['argv'] = [re.sub(r'^([A-Za-z_]*(?:KEY|TOKEN|SECRET|PASSW)[A-Za-z_]*=).*', r'\1<redacted>', x, flags=re.I)
                             for x in L['argv']]
                write_json(a / 'launch.redacted.json', L)
                rec['launch'] = L
            except (FileNotFoundError, ValueError):
                pass
            pl = a / 'placement.jsonl'
            rec['placement'] = [json.loads(l) for l in pl.read_text().splitlines()] if pl.exists() else []
            rec['containers'] = []
            for c in sorted((a / 'containers').glob('*.json')) if (a / 'containers').is_dir() else []:
                try:
                    ins = json.loads(c.read_text())[0]
                    hc = ins.get('HostConfig') or {}
                    rec['containers'].append({
                        'id': ins['Id'][:12], 'name': ins.get('Name'), 'image': (ins.get('Config') or {}).get('Image'),
                        'image_id': ins.get('Image'), 'cgroup_parent': hc.get('CgroupParent'),
                        'cpuset_cpus': hc.get('CpusetCpus'), 'cpuset_mems': hc.get('CpusetMems'),
                        'nano_cpus': hc.get('NanoCpus'), 'exit_code': (ins.get('State') or {}).get('ExitCode')})
                except (ValueError, KeyError, IndexError):
                    pass
            attempts.append(rec)
        outputs = [self.sub_tokens(p, jid, row['attempt'], row['slot']) for p in spec.get('outputs', [])]
        roots = [jd] + [Path(p) for p in outputs if Path(p).exists()]
        files = []
        for root in roots:
            for f in ([root] if root.is_file() else
                      sorted(x for x in root.rglob('*') if x.is_file() and not x.is_symlink())):
                if f.name == 'launch.json':
                    continue
                st = f.stat()
                r = {'path': str(f), 'size': st.st_size, 'mtime': round(st.st_mtime, 3)}
                if st.st_size <= self.cfg['hash_max_bytes']:
                    r['sha256'] = sha256_file(f)
                files.append(r)
        sp = dict(spec)
        if 'env' in sp:
            sp['env'] = {k: ('<redacted>' if SECRET_RE.search(k) else v) for k, v in sp['env'].items()}
        slot = self.topo.by_name.get(row['slot'])
        manifest = {
            'format': 'slotd-archive/1', 'host': host, 'slotd_version': self.version, 'archived': now(),
            'job': {k: row[k] for k in row.keys() if k not in ('spec', 'runner_start')}, 'spec': sp,
            'slot': slot.to_json() if slot else {'name': 'host', 'cpus': fmt_cpulist(self.topo.reserved),
                                                  'mems': fmt_cpulist(self.topo.host_mems)},
            'topology': self.topo.to_json(), 'attempts': attempts, 'events': events, 'outputs': outputs,
            'missing_outputs': [p for p in outputs if not Path(p).exists()],
            'files': files, 'total_bytes': sum(f['size'] for f in files)}
        dest = row['archive_dest']
        uploads = []
        if dest:
            tar = out_dir / (base + '.tar.zst')
            rel = ' '.join(shlex.quote(str(r).lstrip('/')) for r in roots)
            r = run(['ionice', '-c3', 'nice', '-n', '10', 'bash', '-o', 'pipefail', '-c',
                     'tar -C / --exclude=launch.json -cf - %s | zstd -q -T2 -3 -f -o %s' % (rel, shlex.quote(str(tar)))],
                    timeout=6 * 3600)
            if r.returncode:
                raise RuntimeError('tar: %s' % r.stderr[-500:])
            manifest['tarball'] = {'name': tar.name, 'size': tar.stat().st_size, 'sha256': sha256_file(tar)}
            uploads.append(tar)
        man = out_dir / (base + '.manifest.json')
        write_json(man, manifest)
        write_json(jd / 'manifest.json', manifest)
        uploads.append(man)
        url = str(man)
        if dest:
            kind = self.archive_target(dest)
            for f in uploads:
                if kind == 'path':
                    Path(dest).mkdir(parents=True, exist_ok=True)
                    r = run(['ionice', '-c3', 'cp', '-f', str(f), str(Path(dest) / f.name)], timeout=6 * 3600)
                else:
                    r = run([x.replace('{file}', str(f)).replace('{dest}', dest.rstrip('/'))
                             for x in self.cfg['archivers'][kind]], timeout=6 * 3600)
                if r.returncode:
                    raise RuntimeError('upload of %s: %s' % (f.name, (r.stderr or r.stdout)[-500:]))
            url = dest.rstrip('/') + '/' + uploads[0].name
            for f in uploads[:-1]:
                f.unlink()          # the tarball lives at the destination; the manifest stays local too
        msg = '%d files, %.1f MB%s' % (len(files), manifest['total_bytes'] / 1e6,
                                       ' -> %s' % url if dest else ' (manifest only)')
        with self.lock:
            self.update(jid, archive_state='done', archive_url=url, archive_msg=msg)
        self.event(jid, 'archive', msg)

    # ------------------------------------------------------------------ runners
    def signal_runner(self, row, sig):
        pid = row['runner_pid']
        if pid and proc_starttime(pid) == row['runner_start']:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass

    def runner_alive(self, row):
        pid = row['runner_pid']
        p = self.procs.get(pid)
        if p is not None and p.poll() is not None:
            del self.procs[pid]
        return bool(pid) and proc_starttime(pid) == row['runner_start']

    def start(self, row, slot):
        """Write the attempt's launch.json and start its runner (detached, its own session)."""
        spec = json.loads(row['spec'])
        attempt = row['attempt'] + 1
        jid = row['id']
        d = self.job_dir(jid) / ('a%d' % attempt)
        d.mkdir(parents=True, exist_ok=True)
        cg = self.pfx + (slot.name if slot else 'host')
        cpus = fmt_cpulist(slot.cpus) if slot else fmt_cpulist(self.topo.reserved)
        mems = fmt_cpulist(slot.mems) if slot else fmt_cpulist(self.topo.host_mems)
        gpus = ','.join(map(str, slot.gpus)) if slot else ''
        def sub(s):
            return self.sub_tokens(s, jid, attempt, slot.name if slot else 'host')

        env = {'SLOTD_JOB': str(jid), 'SLOTD_ATTEMPT': str(attempt), 'SLOTD_SLOT': slot.name if slot else 'host',
               'SLOTD_GPUS': gpus, 'SLOTD_CPUS': cpus, 'SLOTD_MEMS': mems, 'SLOTD_CGROUP_PARENT': '/' + cg,
               'SLOTD_JOB_DIR': str(self.job_dir(jid)), 'SLOTD_ATTEMPT_DIR': str(d),
               'SLOTD_STATE_DIR': str(self.state_dir)}
        env.update({k: sub(v) for k, v in spec.get('env', {}).items()})
        nocg = self.cfg.get('cgroup_mode') == 'none'
        if slot:
            env['CUDA_VISIBLE_DEVICES'] = gpus
            compose = d / 'compose.slot.yaml'
            compose.write_text(
                '# slotd job %d attempt %d: the main service in slot %s\nservices:\n  main:\n'
                '%s    cpuset: "%s"\n    labels:\n      slotd.job: "%d"\n      slotd.slot: "%s"\n      slotd.state_dir: %s\n'
                % (jid, attempt, slot.name, '' if nocg else '    cgroup_parent: "/%s"\n' % cg, cpus, jid, slot.name,
                   json.dumps(str(self.state_dir))))
            env['SLOTD_COMPOSE'] = str(compose)
        else:
            env['CUDA_VISIBLE_DEVICES'] = ''
        if nocg:
            env.pop('SLOTD_CGROUP_PARENT', None)
        if 'image' in spec:
            argv = ['docker', 'run', '--name', 'slotd-j%d-a%d' % (jid, attempt)]
            argv += ([] if nocg else ['--cgroup-parent=/%s' % cg]) + ['--cpuset-cpus=%s' % cpus, '--cpuset-mems=%s' % mems]
            if slot:
                argv += ['--gpus', '"device=%s"' % gpus]
            for k in sorted(spec.get('env', {})):
                argv += ['-e', '%s=%s' % (k, sub(spec['env'][k]))]
            argv += ['-e', 'SLOTD_JOB=%d' % jid, '-e', 'SLOTD_SLOT=%s' % (slot.name if slot else 'host')]
            argv += [sub(a) for a in spec.get('docker_args', [])]
            argv += ['--label', 'slotd.job=%d' % jid, '--label', 'slotd.slot=%s' % (slot.name if slot else 'host'),
                     '--label', 'slotd.state_dir=%s' % self.state_dir]
            argv += [spec['image']] + [sub(a) for a in spec.get('args', [])]
        else:
            argv = [sub(a) for a in spec['cmd']]
        hold = None
        if slot and self.cfg.get('gpu_hold'):
            hg = list(slot.gpus)
            if spec.get('exclusive') and self.cfg['gpu_hold'].get('exclusive_all', True):
                hg = [g['index'] for g in self.topo.gpus]    # nothing else computes on this host while it runs
            hold = {'cfg': self.cfg['gpu_hold'], 'gpus': hg, 'state_dir': str(self.state_dir),
                    # a timed or exclusive job does not start on GPUs that are not quiet (it gives them back, exit 75)
                    'strict': bool(spec.get('timing') or spec.get('exclusive')),
                    'events': self.cfg.get('gpu_events') or str(self.state_dir / 'gpu-events.jsonl'),
                    'bus': {g['bus'][-12:]: g['index'] for g in self.topo.gpus}}
        slot_mode = job_slot_mode(spec)
        env['SLOTD_SLOT_MODE'] = slot_mode
        if slot and slot_mode == 'OVERSUB':
            env['SLOTD_OVERSUB_WIDTH'] = str(job_oversub_gpus(spec))
        if slot and slot_mode == 'EXCLUSIVE':
            if not nocg:
                try:
                    ensure_cpuset(cg, slot.cpus, slot.mems)
                except OSError:
                    pass
            import hmac, socket
            receipt_secret = (os.environ.get('SLOTD_RECEIPT_SECRET') or self.cfg.get('receipt_secret') or 'slotd-v2-dev-secret').encode()
            receipt_payload = {
                'version': 2,
                'host': socket.gethostname(),
                'job': jid,
                'attempt': attempt,
                'slot': slot.name,
                'slot_mode': 'EXCLUSIVE',
                'job_class': spec.get('class', 'exclusive'),
                'gpus': list(slot.gpus),
                'unshimmed': True,
                'issued_at': round(now(), 3),
                'exclusive_epoch': int(jid * 1000 + attempt),
            }
            canon = json.dumps(receipt_payload, sort_keys=True, separators=(',', ':')).encode()
            receipt_payload['hmac_sha256'] = hmac.new(receipt_secret, canon, hashlib.sha256).hexdigest()
            receipt_path = d / 'exclusive_receipt.json'
            write_json(receipt_path, receipt_payload)
            env['SLOTD_EXCLUSIVE_RECEIPT'] = str(receipt_path)
        launch = {'job': jid, 'attempt': attempt, 'argv': argv, 'env': env, 'cwd': sub(spec.get('cwd', str(d))),
                  'slot_mode': slot_mode,
                  'cgroup': cg, 'cgroup_roots': [] if nocg else [str(CPUSET), str(CPUACCT)],
                  'affinity': (slot.cpus if slot else self.topo.reserved) if nocg else None,
                  'hold': hold, 'env_inherit': self.cfg.get('job_env_inherit', True),
                  'timeout_s': spec.get('timeout_s', self.cfg['default_timeout_s']),
                  'kill_grace_s': spec.get('kill_grace_s', self.cfg['kill_grace_s']),
                  'clock_reset': self.cfg.get('clock_reset') if (slot and slot_mode == 'EXCLUSIVE') else None,
                  'expected_view': {'Cpus_allowed_list': cpus} if nocg else {'Cpus_allowed_list': cpus, 'Mems_allowed_list': mems}}
        write_json(d / 'launch.json', launch)
        log = open(d / 'runner.log', 'ab')
        p = subprocess.Popen([self.cfg['python'], str(HERE / 'runner.py'), str(d)], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        log.close()
        self.procs[p.pid] = p
        st = None
        for _ in range(50):
            st = proc_starttime(p.pid)
            if st:
                break
            time.sleep(0.02)
        self.update(jid, state='RUNNING', attempt=attempt, slot=slot.name if slot else 'host', started=now(),
                    ended=None, exit_code=None, reason=None, runner_pid=p.pid, runner_start=st, wait_reason=None,
                    cancel_requested=0, flags='')
        self.event(jid, 'start', 'attempt %d on %s (GPUs %s, CPUs %s, mems %s), runner pid %d' % (
            attempt, slot.name if slot else 'host slice', gpus or '-', cpus, mems, p.pid))

    def finish(self, row):
        """The runner ended: record its exit.json (or LOST) and apply the retry rule."""
        d = self.attempt_dir(row)
        ex = None
        try:
            ex = json.loads((d / 'exit.json').read_text())
        except (FileNotFoundError, ValueError):
            pass
        t = now()
        if ex is None:
            self.cleanup_lost(row)
            state, code, reason = 'LOST', None, 'runner ended without exit.json'
        else:
            code = ex.get('exit_code')
            reason = ex.get('reason')
            if row['reason'] == 'placement':
                state, reason = 'FAILED', 'placement'
            elif reason == 'cancelled':
                state = 'CANCELLED'
            elif reason == 'timeout':
                state = 'TIMEOUT'
            else:
                state = 'SUCCEEDED' if code == 0 else 'FAILED'
                note = self.suspension(row) if code and code == self.cfg['suspend_exit'] else None
                if note:
                    state, reason = 'SUSPENDED', note
        for g in (self.topo.by_name[row['slot']].gpus if row['slot'] in self.topo.by_name else []):
            self.gpu_last_busy[g] = t
        spec = json.loads(row['spec'])
        r = spec.get('retry') or {}
        if (state == 'FAILED' and reason != 'placement' and code in r.get('on_exit', [])
                and row['attempt'] < r.get('max', 1) and not row['cancel_requested']):
            self.update(row['id'], state='QUEUED', slot=None, ended=t, exit_code=code, reason='retry',
                        not_before=t + r.get('backoff_s', 0), runner_pid=None, runner_start=None)
            self.event(row['id'], 'retry', 'attempt %d exit %s; attempt %d after %d s' % (
                row['attempt'], code, row['attempt'] + 1, r.get('backoff_s', 0)))
            return
        self.update(row['id'], state=state, ended=t, exit_code=code, reason=reason, runner_pid=None)
        self.event(row['id'], 'end', '%s (exit %s, %s) after %.0f s on %s' % (
            state, code, reason, t - (row['started'] or t), row['slot']))
        self.request_archive(row['id'])

    def suspension(self, row):
        """The note of the job's suspend.json when it records a suspension of this attempt, else None."""
        try:
            sus = json.loads((self.job_dir(row['id']) / 'suspend.json').read_text())
        except (FileNotFoundError, ValueError):
            return None
        if not isinstance(sus, dict) or sus.get('state') != 'suspended' or sus.get('attempt') != row['attempt']:
            return None
        return str(sus.get('note') or 'suspended')[:200]

    def cleanup_lost(self, row):
        d = self.attempt_dir(row)
        try:
            child = json.loads((d / 'child.json').read_text())
        except (FileNotFoundError, ValueError):
            child = None
        pg = (child or {}).get('pgid')
        if pg:
            # only if that number is still the job's command (same start time): after a pod restart, or long after the
            # runner died, it can be anyone's (an operator's keepalive), and nothing is signalled then
            cur, rec = proc_starttime(pg), child.get('starttime')
            if rec and cur == rec:
                try:
                    os.killpg(pg, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            elif cur is not None:
                self.event(row['id'], 'cleanup', 'pid %d is not this job\'s command (start %s, recorded %s): not '
                           'signalled' % (pg, cur, rec))
        ids = run(['docker', 'ps', '-aq', '--filter', 'label=slotd.job=%d' % row['id'],
                   '--filter', 'label=slotd.state_dir=%s' % self.state_dir]).stdout.split()
        if ids:
            run(['docker', 'rm', '-f'] + ids, timeout=120)
        h = self.holds()
        if h:                  # its runner is gone without giving its GPUs back (killed, pod restarted)
            got = h.release(row['id'], row['attempt'], reason='LOST: the runner is gone')
            if got:
                self.event(row['id'], 'gpu-released', 'GPUs %s given back to the keepalive (job LOST)' % got)

    def holds(self):
        if not self.cfg.get('gpu_hold'):
            return None
        if not (HERE / 'gpuhold.py').is_file():
            raise RuntimeError('gpu_hold is configured, but optional gpuhold.py module is not installed in %s' % HERE)
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import gpuhold
        return gpuhold.Holds(self.cfg['gpu_hold'], self.state_dir,
                             self.cfg.get('gpu_events') or self.state_dir / 'gpu-events.jsonl')

    def recover_holds(self):
        """At boot: GPUs still marked in the ledger for jobs that do not run any more (their runner gave nothing back:
        a pod restart, a killed runner). RUNNING jobs whose runner is gone are LOST at the first tick (cleanup_lost)."""
        h = self.holds()
        if not h:
            return
        live = {r['id'] for r in self.db.execute("SELECT id FROM jobs WHERE state='RUNNING'")}
        for job, gpus in h.release_stale(live).items():
            if gpus:
                self.event(job, 'gpu-released', 'boot: GPUs %s of a job that no longer runs given back' % gpus)

    def reconcile(self):
        for row in self.db.execute("SELECT * FROM jobs WHERE state='RUNNING' ORDER BY id").fetchall():
            if self.runner_alive(row):
                spec = json.loads(row['spec'])
                limit = (row['started'] or now()) + spec.get('timeout_s', self.cfg['default_timeout_s']) \
                    + spec.get('kill_grace_s', self.cfg['kill_grace_s']) + 120
                if now() > limit:
                    self.event(row['id'], 'stuck', 'runner %d past its timeout; killed' % row['runner_pid'])
                    self.signal_runner(row, signal.SIGKILL)
                    self.cleanup_lost(row)
                continue
            self.finish(row)

    # ------------------------------------------------------------------ scheduling
    def schedule(self):
        t = now()
        if self.paused():
            for row in self.db.execute("SELECT * FROM jobs WHERE state='QUEUED'").fetchall():
                self.wait(row, 'scheduling paused')
            return
        holders = self.holders()
        drained = {r['slot'] for r in self.db.execute('SELECT slot FROM drained')}
        drained_gpus = {g for s in drained for g in self.topo.slot_gpus(s)}
        running = self.db.execute("SELECT * FROM jobs WHERE state='RUNNING'").fetchall()
        exclusive_running = [r for r in running if json.loads(r['spec']).get('exclusive')]
        host_running = sum(1 for r in running if r['slot'] == 'host')
        reserved = set()
        head_blocked = None
        gangs_done = set()
        queued = self.db.execute("SELECT * FROM jobs WHERE state='QUEUED' ORDER BY priority DESC, id").fetchall()
        for row in queued:
            spec = json.loads(row['spec'])
            # dependencies
            deps = [self.job(x) for x in spec.get('after', [])]
            bad = [d for d in deps if d['state'] in TERMINAL and d['state'] != 'SUCCEEDED']
            if bad:
                self.update(row['id'], state='CANCELLED', ended=t, reason='dependency j%d %s' % (bad[0]['id'], bad[0]['state']))
                self.event(row['id'], 'cancel', 'dependency j%d ended %s' % (bad[0]['id'], bad[0]['state']))
                continue
            waiting = [d for d in deps if d['state'] != 'SUCCEEDED']
            if waiting:
                self.wait(row, 'waiting for j%s' % ',j'.join(str(d['id']) for d in waiting))
                continue
            if row['not_before'] and row['not_before'] > t:
                self.wait(row, 'retry backoff until %s' % stamp(row['not_before']))
                continue
            if exclusive_running:
                self.wait(row, 'exclusive job j%d is running' % exclusive_running[0]['id'])
                continue
            if head_blocked is not None and json.loads(head_blocked['spec']).get('exclusive'):
                self.wait(row, 'exclusive job j%d is first in line' % head_blocked['id'])
                continue
            gpus = spec.get('gpus', 0)
            if gpus == 0 and not spec.get('gang'):
                if host_running >= self.cfg['host_concurrency']:
                    self.wait(row, 'host slice full (%d host jobs running)' % host_running)
                    continue
                self.start(row, None)
                host_running += 1
                running = running + [row]
                continue
            if spec.get('exclusive') and running:
                self.wait(row, 'exclusive: waiting for j%s to end' % ',j'.join(str(r['id']) for r in running))
                if head_blocked is None:
                    head_blocked = row
                continue
            if spec.get('gang'):
                if spec['gang'] in gangs_done:
                    continue
                gangs_done.add(spec['gang'])
                members = [r for r in queued if json.loads(r['spec']).get('gang') == spec['gang']]
                need = max(spec.get('gang_size', 1), len(members))
                plan, tent_h, tent_r, problem, unready = [], {g: list(rs) for g, rs in holders.items()}, set(reserved), None, set()
                if len(members) < need:
                    problem = '%d of %d members queued' % (len(members), need)
                for m in members:
                    if problem:
                        break
                    ms = json.loads(m['spec'])
                    if any(self.job(x)['state'] != 'SUCCEEDED' for x in ms.get('after', [])) or \
                            (m['not_before'] and m['not_before'] > t):
                        problem = 'j%d is not ready (dependency or backoff)' % m['id']
                        unready.add(m['id'])
                        break
                    if not ms.get('gpus'):
                        # a member without GPUs runs in the host slice, but only when the whole gang starts (11-22:
                        # it started on its own, and the gang then waited forever for a member that had ended)
                        if host_running + sum(1 for _, b in plan if b is None) >= self.cfg['host_concurrency']:
                            problem = 'j%d: host slice full (%d host jobs running)' % (m['id'], host_running)
                            break
                        plan.append((m, None))
                        continue
                    best, why, cands = self.pick(ms, tent_h, drained_gpus, tent_r, t)
                    if best is None:
                        problem = 'j%d: no free %d-GPU slot: %s' % (m['id'], ms.get('gpus', 0), '; '.join(why))
                        break
                    plan.append((m, best))
                    for g in best.gpus:
                        tent_h.setdefault(g, []).append(m)
                if problem:
                    for m in members:          # the gang holds the slots it will get, like any blocked job
                        if m['id'] in unready:
                            continue           # keeps its own reason (waiting for its dependency)
                        ms = json.loads(m['spec'])
                        if ms.get('gpus') and not unready and len(members) >= need:   # incomplete/unready gangs hold nothing
                            _, _, cands = self.pick(ms, holders, drained_gpus, reserved, t)
                            reserved |= set(self.target(cands, holders, drained_gpus, reserved).gpus)
                        self.wait(m, 'gang %s waits: %s' % (spec['gang'], problem))
                    continue
                for m, best in plan:           # every member starts in this one pass
                    self.start(m, best)
                    if best is None:
                        host_running += 1
                    for g in (best.gpus if best else ()):
                        holders.setdefault(g, []).append(self.job(m['id']))
                    running = running + [m]
                self.event(None, 'gang', '%s: %s started together' % (
                    spec['gang'], ', '.join('j%d on %s' % (m['id'], b.name if b else 'host') for m, b in plan)))
                continue
            best, why, cands = self.pick(spec, holders, drained_gpus, reserved, t)
            if best is not None:
                self.start(row, best)
                for g in best.gpus:
                    holders.setdefault(g, []).append(self.job(row['id']))
                running = running + [row]
                if spec.get('exclusive'):
                    exclusive_running = [row]
                continue
            # Every ready job that cannot start holds the slot it will get, so no later job takes those GPUs
            # first (a timing job's longer idle watch must not let a later job in).
            first = head_blocked is None
            if first:
                head_blocked = row
            target = self.target(cands, holders, drained_gpus, reserved)
            reserved |= set(target.gpus)
            self.wait(row, 'no free %d-GPU slot: %s; %sholds %s' % (gpus, '; '.join(why),
                                                                    'first in line, ' if first else '', target.name))

    def pick(self, spec, holders, drained_gpus, reserved, t):
        # (best slot or None, reasons per slot, candidates) for a GPU job under the current holdings
        gpus = spec.get('gpus', 0)
        watch = spec.get('idle_watch_s', self.cfg['timing_idle_watch_s'] if spec.get('timing')
                         else self.cfg['idle_watch_s'])
        cands = [s for s in self.topo.slots if s.size == gpus and spec.get('slot') in (None, s.name)]
        why, ok = [], []
        for s in cands:
            r = self.slot_problem(s, holders, drained_gpus, reserved, watch, t, spec=spec)
            if r:
                why.append('%s %s' % (s.name, r))
            else:
                ok.append(s)
        if not ok:
            return None, why, cands
        if job_slot_mode(spec) == 'OVERSUB':
            # Pack onto already-OVERSUB halves first (keeping empty halves whole for 8G jobs & Final Judges),
            # preferring the active oversub half with the fewest logical units used so far.
            def oversub_key(s):
                touch = {r['id']: r for g in s.gpus for r in holders.get(g, ())}
                used = sum(job_oversub_gpus(r['spec']) for r in touch.values())
                return (0 if touch else 1, used, not s.aligned, s.gpus[0])
            return min(ok, key=oversub_key), why, cands

        def free_after(s):
            nodes = {self.topo.gpu_node[g] for g in s.gpus}
            free = [g for g in self.topo.gpu_node if self.topo.gpu_node[g] in nodes and not holders.get(g)
                    and g not in self.foreign and g not in drained_gpus]
            return len(free) - s.size

        free_now = {g for g in self.topo.gpu_node if not holders.get(g) and g not in self.foreign
                    and g not in drained_gpus and g not in reserved}
        bigger = sorted({x.size for x in self.topo.slots if x.size > 1}, reverse=True)

        def kept(s):
            rest = free_now - set(s.gpus)
            return tuple(-self.topo.capacity(rest, k) for k in bigger)
        return min(ok, key=lambda s: (free_after(s), kept(s), not s.aligned, s.gpus[0])), why, cands

    def target(self, cands, holders, drained_gpus, reserved):
        return min([s for s in cands if not set(s.gpus) & drained_gpus] or cands,
                   key=lambda s: (sum(1 for g in s.gpus if holders.get(g) or g in self.foreign or g in reserved),
                                  not s.aligned, s.gpus[0]))

    def slot_problem(self, s, holders, drained_gpus, reserved, watch, t, spec=None):
        mode = job_slot_mode(spec) if spec is not None else 'EXCLUSIVE'
        touch = {r['id']: r for g in s.gpus for r in holders.get(g, ())}
        if mode != 'OVERSUB':
            for g in s.gpus:
                if holders.get(g):
                    return 'GPU %d held by j%d' % (g, holders[g][0]['id'])
        else:
            for g in s.gpus:
                for r in holders.get(g, ()):
                    if job_slot_mode(r['spec']) != 'OVERSUB' or r['slot'] != s.name:
                        return 'GPU %d held by j%d (exclusive)' % (g, r['id'])
        for g in s.gpus:
            if g in drained_gpus:
                return 'drained'
        for g in s.gpus:
            if g in self.foreign:
                p = self.foreign[g][0]
                return 'GPU %d used outside slotd (pid %d, cpuset %s)' % (g, p['pid'], p['cgroup'])
        for g in s.gpus:
            if g in reserved:
                return 'held for an earlier job'
        if mode == 'OVERSUB' and touch:
            # An OVERSUB label alone does not make a job participate in leasing.
            # Allow opaque commands to run alone, never beside a broker client.
            broker = job_broker_socket(spec)
            if not broker or any(job_broker_socket(r['spec']) != broker for r in touch.values()):
                return 'sharing requires the same declared broker socket'
            req_units = job_oversub_gpus(spec)
            factor = min([job_oversub_max(spec)] + [job_oversub_max(r['spec']) for r in touch.values()])
            used_units = sum(job_oversub_gpus(r['spec']) for r in touch.values())
            max_units = s.size * factor
            max_jobs = self.cfg.get('oversub_max_jobs_per_half', 4)
            if used_units + req_units > max_units:
                return 'oversub full (%d+%d/%d units)' % (used_units, req_units, max_units)
            if len(touch) >= max_jobs:
                return 'oversub full (%d/%d jobs)' % (len(touch), max_jobs)
            return None
        if self.cfg.get('gpu_watch') == 'held':
            return None         # the keepalive keeps idle GPUs busy; the job's runner waits for them after taking them
        idle = min(t - self.gpu_last_busy[g] for g in s.gpus)
        if idle < watch:
            return 'idle %.0f/%d s' % (idle, watch)
        return None

    def wait(self, row, reason):
        if row['wait_reason'] != reason:
            self.update(row['id'], wait_reason=reason)
        shape = re.sub(r'idle \d+/', 'idle ?/', reason)       # an idle countdown is not a new reason
        if self.last_wait.get(row['id']) != shape:
            self.last_wait[row['id']] = shape
            self.event(row['id'], 'wait', reason)

    # ------------------------------------------------------------------ host confinement
    def confine(self):
        # confine_host: user processes left in the root cpuset (platform daemons, cron jobs, ssh sessions, the docker
        # and kubelet daemons) move into the host slice; their children inherit it. confine_cgroups: those cpuset
        # subtrees (image builds) get the host CPUs, children first (a v1 parent must cover its children).
        moved = 0
        if self.cfg.get('cgroup_mode') == 'none':
            return
        if self.cfg['confine_host']:
            dest = CPUSET / (self.pfx + 'host') / 'cgroup.procs'
            for line in (CPUSET / 'cgroup.procs').read_text().split():
                pid = int(line)
                if pid == 1:
                    continue
                try:
                    stat = Path('/proc/%d/stat' % pid).read_text()
                    if int(stat[stat.rindex(')') + 2:].split()[6]) & PF_KTHREAD:
                        continue
                    if stat[stat.index('(') + 1:stat.rindex(')')] in self.cfg['confine_exclude']:
                        continue
                    dest.write_text(str(pid))
                    moved += 1
                except (OSError, ValueError):
                    pass          # gone, or a process the kernel keeps in the root
        want_c, want_m = fmt_cpulist(self.topo.reserved), fmt_cpulist(self.topo.host_mems)
        changed = 0
        for sub in self.cfg['confine_cgroups']:
            top = CPUSET / sub
            if not top.is_dir():
                continue
            dirs = sorted((d for d in [top, *top.rglob('*')] if d.is_dir()), key=lambda d: -len(d.parts))
            for d in dirs:
                try:
                    if read(d / 'cpuset.cpus') != want_c:
                        (d / 'cpuset.cpus').write_text(want_c)
                        changed += 1
                    if read(d / 'cpuset.mems') != want_m:
                        (d / 'cpuset.mems').write_text(want_m)
                except OSError:
                    pass
        if moved or changed:
            self.once('confine', (moved > 0, changed > 0, int(now() // 600)),
                      'host slice: moved %d root-cgroup processes, set %d build cgroups to CPUs %s' % (
                          moved, changed, want_c))

    # ------------------------------------------------------------------ main loop
    def tick(self):
        try:
            self.sample_gpus()
        except Exception as e:      # never stop scheduling on an observation error
            self.once('error', 'sample:%s' % e, 'GPU sampling failed: %r' % e)
        try:
            self.confine()
        except Exception as e:
            self.once('error', 'confine:%s' % e, 'host confinement failed: %r' % e)
        with self.lock:
            self.reconcile()
            holders = self.holders()
            try:
                self.audit(holders)
            except Exception as e:
                self.once('error', 'audit:%s' % e, 'audit failed: %r' % e)
            if now() - self.last_telemetry >= self.cfg['telemetry_s']:
                self.last_telemetry = now()
                try:
                    self.telemetry(holders)
                except Exception as e:
                    self.once('error', 'telemetry:%s' % e, 'telemetry failed: %r' % e)
            self.schedule()

    def loop(self):
        orphans = run(['docker', 'ps', '-aq', '--filter', 'label=slotd.job',
                       '--filter', 'label=slotd.state_dir=%s' % self.state_dir]).stdout.split()
        live = {str(r['id']) for r in self.db.execute("SELECT id FROM jobs WHERE state='RUNNING'")}
        for cid in orphans:
            j = run(['docker', 'inspect', '-f', '{{index .Config.Labels "slotd.job"}}', cid]).stdout.strip()
            if j not in live:
                run(['docker', 'rm', '-f', cid])
                self.event(int(j) if j.isdigit() else None, 'orphan', 'removed container %s of a finished job' % cid[:12])
        while not self.stop.is_set():
            t0 = now()
            try:
                self.tick()
            except Exception:
                self.event(None, 'error', traceback.format_exc().strip().splitlines()[-1])
                traceback.print_exc()
            self.stop.wait(max(0.2, self.cfg['tick_s'] - (now() - t0)))

    # ------------------------------------------------------------------ views
    def slot_states(self):
        t = now()
        holders = self.holders()
        drained = {r['slot']: r['note'] for r in self.db.execute('SELECT slot, note FROM drained')}
        out = []
        for s in self.topo.slots:
            st = s.to_json()
            touch = {r['id']: r for g in s.gpus for r in holders.get(g, ())}
            held = sorted(touch)
            st['oversub_units'] = sum(job_oversub_gpus(r['spec']) for r in touch.values()) if touch else 0
            st['slot_mode'] = ('OVERSUB' if touch and all(job_slot_mode(r['spec']) == 'OVERSUB' and r['slot'] == s.name for r in touch.values())
                               else ('EXCLUSIVE' if touch else 'FREE'))
            fg = sorted(g for g in s.gpus if g in self.foreign)
            st['held_by'] = held
            st['foreign_gpus'] = fg
            st['drained'] = s.name in drained
            st['idle_s'] = round(min(t - self.gpu_last_busy[g] for g in s.gpus))
            st['state'] = ('held by ' + ','.join('j%d' % h for h in held) if held else
                           'drained' if s.name in drained else
                           'foreign use on GPU ' + ','.join(map(str, fg)) if fg else 'free')
            out.append(st)
        return out

    def job_json(self, row, events=False):
        d = dict(row)
        d['spec'] = json.loads(d['spec'])
        d['job_dir'] = str(self.job_dir(row['id']))
        if events and row['started']:
            # GPU use from outside slotd on this host while the job ran (any GPU): foreign + intruder events
            d['outside_gpu_use'] = [dict(e) for e in self.db.execute(
                "SELECT ts, job, kind, msg FROM events WHERE kind IN ('foreign', 'intruder') AND ts >= ? AND ts <= ? "
                "AND (job IS NULL OR job = ? OR kind = 'intruder') ORDER BY id",
                (row['started'], row['ended'] or now(), row['id']))]
        if events and row['state'] == 'SUSPENDED':
            try:
                d['suspend'] = json.loads((self.job_dir(row['id']) / 'suspend.json').read_text())
            except (FileNotFoundError, ValueError):
                d['suspend'] = None
        if events:
            d['events'] = [dict(e) for e in self.db.execute(
                'SELECT ts, kind, msg FROM events WHERE job=? ORDER BY id', (row['id'],))]
            pl = self.attempt_dir(row) / 'placement.jsonl' if row['attempt'] else None
            d['placement'] = ([json.loads(l) for l in pl.read_text().splitlines()] if pl and pl.exists() else [])
            d['attempts'] = []
            for a in range(1, row['attempt'] + 1):
                ad = self.job_dir(row['id']) / ('a%d' % a)
                rec = {'attempt': a}
                for f in ('exit', 'runner'):
                    try:
                        rec[f] = json.loads((ad / (f + '.json')).read_text())
                    except (FileNotFoundError, ValueError):
                        pass
                d['attempts'].append(rec)
        return d

    def status_html(self):
        with self.lock:
            slots = self.slot_states()
            jobs = self.db.execute('SELECT * FROM jobs ORDER BY id DESC LIMIT 60').fetchall()
            events = self.db.execute('SELECT * FROM events ORDER BY id DESC LIMIT 40').fetchall()
        e = html.escape
        rows = ''.join('<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
            e(s['name']), e(','.join(map(str, s['gpus']))), e(s['cpus']), e(s['mems']),
            e(s['state']), '%d s' % s['idle_s']) for s in slots)
        jrows = ''.join('<tr><td>j%d</td><td>%s</td><td>%d</td><td class="%s">%s</td><td>%s</td><td>%s</td>'
                        '<td>%s</td><td>%s</td><td>%s</td></tr>' % (
                            j['id'], e(j['name']), j['gpus'], e(j['state'].lower()), e(j['state']), e(j['slot'] or ''),
                            stamp(j['started']), stamp(j['ended']), '' if j['exit_code'] is None else j['exit_code'],
                            e(j['wait_reason'] or j['reason'] or j['flags'] or '')) for j in jobs)
        erows = ''.join('<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
            stamp(v['ts']), 'j%d' % v['job'] if v['job'] else '', e(v['kind']), e(v['msg'])) for v in events)
        return ('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10"><title>slotd</title>'
                '<style>body{font:13px/1.4 system-ui,sans-serif;margin:16px;color:#222}table{border-collapse:collapse;'
                'margin-bottom:18px}td,th{border-bottom:1px solid #ddd;padding:3px 8px;text-align:left;vertical-align:top}'
                'th{background:#f4f4f4}.running{color:#06c}.succeeded{color:#080}.failed,.lost,.timeout{color:#c00}.suspended{color:#808}'
                '.queued{color:#a60}</style><h2>slotd on %s</h2><p>reserved CPUs (host slice) %s</p>'
                '<h3>Slots</h3><table><tr><th>slot</th><th>GPUs</th><th>CPUs</th><th>mems</th><th>state</th>'
                '<th>GPUs idle</th></tr>%s</table><h3>Jobs</h3><table><tr><th>id</th><th>name</th><th>GPUs</th>'
                '<th>state</th><th>slot</th><th>started</th><th>ended</th><th>exit</th><th>note</th></tr>%s</table>'
                '<h3>Events</h3><table>%s</table>' % (e(os.uname().nodename), e(fmt_cpulist(self.topo.reserved)),
                                                       rows, jrows, erows))


# ------------------------------------------------------------------------------------------------------------ API
def make_handler(dm):
    class Handler(BaseHTTPRequestHandler):
        """GET  /                       status page
           GET  /api/host               topology and slots
           GET  /api/slots              slot states
           GET  /api/jobs[?all=1]       jobs (default: unfinished + the last 50)
           GET  /api/jobs/<id>          one job with its events and placement checks
           GET  /api/jobs/<id>/log?n=N  the last N lines of the current attempt's output
           GET  /api/jobs/<id>/telemetry?n=N  CPU/GPU samples of the job's slot (every telemetry_s)
           GET  /api/jobs/<id>/files[?path=REL]  the job directory's files, or one file (8 MB at most)
           GET  /api/jobs/<id>/archive  archive state and manifest
           GET  /api/events?since=<id>  events after an id
           POST /api/jobs               submit a spec -> {"id", "existing"}
           GET  /api/status             version, pid, paused
           POST /api/pause | /api/resume  stop/restart placing jobs (submissions still accepted)
           POST /api/jobs/<id>/cancel
           POST /api/jobs/<id>/archive  (body {"dest": ...} optional) archive again
           POST /api/slots/<name>/drain | /undrain   (body {"note": ...})"""

        def log_message(self, fmt, *args):
            pass

        def send(self, code, obj, ctype='application/json'):
            body = (obj if isinstance(obj, str) else json.dumps(obj, indent=1, default=str)).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            p = u.path.rstrip('/')
            try:
                if p == '':
                    return self.send(200, dm.status_html(), 'text/html')
                if p == '/api/host':
                    return self.send(200, dm.topo.to_json())
                if p == '/api/status':
                    with dm.lock:
                        last = dm.db.execute('SELECT MAX(id) AS m FROM events').fetchone()['m'] or 0
                        return self.send(200, {'version': dm.version, 'pid': os.getpid(), 'up_since': dm.started_at,
                                               'paused': dm.paused(), 'host': os.uname().nodename,
                                               'last_event': last})
                if p == '/api/slots':
                    with dm.lock:
                        return self.send(200, dm.slot_states())
                if p == '/api/jobs':
                    with dm.lock:
                        if q.get('all'):
                            rows = dm.db.execute('SELECT * FROM jobs ORDER BY id').fetchall()
                        else:
                            rows = dm.db.execute(
                                "SELECT * FROM jobs WHERE state IN ('QUEUED','RUNNING') OR id IN "
                                "(SELECT id FROM jobs ORDER BY id DESC LIMIT 50) ORDER BY id").fetchall()
                        return self.send(200, [dm.job_json(r) for r in rows])
                m = re.fullmatch(r'/api/jobs/(\d+)/(telemetry|files|archive)', p)
                if m:
                    with dm.lock:
                        row = dm.job(int(m.group(1)))
                    if not row:
                        return self.send(404, {'error': 'no such job'})
                    jd = dm.job_dir(row['id'])
                    a = int(q.get('attempt', [row['attempt']])[0])
                    if m.group(2) == 'telemetry':
                        f = jd / ('a%d' % a) / 'telemetry.csv'
                        lines = f.read_text().splitlines() if f.exists() else []
                        n = int(q.get('n', ['20'])[0])
                        return self.send(200, '\n'.join(lines[:1] + lines[1:][-n:]) + '\n', 'text/plain')
                    if m.group(2) == 'archive':
                        f = jd / 'manifest.json'
                        return self.send(200, {'state': row['archive_state'], 'dest': row['archive_dest'],
                                               'url': row['archive_url'], 'msg': row['archive_msg'],
                                               'manifest': json.loads(f.read_text()) if f.exists() else None})
                    rel = q.get('path', [None])[0]
                    if rel is None:
                        return self.send(200, [{'path': str(x.relative_to(jd)), 'size': x.stat().st_size}
                                               for x in sorted(jd.rglob('*')) if x.is_file() and x.name != 'launch.json'])
                    f = (jd / rel).resolve()
                    if jd.resolve() not in f.parents or not f.is_file() or f.name == 'launch.json':
                        return self.send(404, {'error': 'no such file in the job directory'})
                    with open(f, 'rb') as fh:
                        return self.send(200, fh.read(8 << 20).decode(errors='replace'), 'text/plain')
                m = re.fullmatch(r'/api/jobs/(\d+)(/log)?', p)
                if m:
                    with dm.lock:
                        row = dm.job(int(m.group(1)))
                        if not row:
                            return self.send(404, {'error': 'no such job'})
                        if m.group(2):
                            n = int(q.get('n', ['100'])[0])
                            a = int(q.get('attempt', [row['attempt']])[0])
                            f = dm.job_dir(row['id']) / ('a%d' % a) / 'output.log'
                            lines = f.read_text(errors='replace').splitlines()[-n:] if f.exists() else []
                            return self.send(200, '\n'.join(lines) + '\n', 'text/plain')
                        return self.send(200, dm.job_json(row, events=True))
                if p == '/api/events':
                    since = int(q.get('since', ['0'])[0])
                    with dm.lock:
                        rows = dm.db.execute('SELECT * FROM events WHERE id>? ORDER BY id LIMIT 1000', (since,))
                        return self.send(200, [dict(r) for r in rows])
                return self.send(404, {'error': 'not found'})
            except Exception as e:
                return self.send(500, {'error': repr(e)})

        def do_POST(self):
            p = urlparse(self.path).path.rstrip('/')
            n = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except ValueError:
                return self.send(400, {'error': 'body is not JSON'})
            try:
                if p == '/api/jobs':
                    try:
                        jid, existing = dm.submit(body)
                    except SpecError as e:
                        return self.send(400, {'error': str(e)})
                    return self.send(200 if existing else 201, {'id': jid, 'existing': existing})
                m = re.fullmatch(r'/api/jobs/(\d+)/cancel', p)
                if m:
                    return self.send(200, {'result': dm.cancel(int(m.group(1)))})
                m = re.fullmatch(r'/api/jobs/(\d+)/archive', p)
                if m:
                    with dm.lock:
                        return self.send(200, {'result': dm.request_archive(int(m.group(1)), body.get('dest'))})
                if p in ('/api/pause', '/api/resume'):
                    dm.pause(p == '/api/pause')
                    return self.send(200, {'paused': p == '/api/pause'})
                m = re.fullmatch(r'/api/slots/([^/]+)/(drain|undrain)', p)
                if m:
                    ok = dm.drain(m.group(1), m.group(2) == 'drain', str(body.get('note', '')))
                    return self.send(200 if ok else 404, {'ok': ok})
                return self.send(404, {'error': 'not found'})
            except Exception as e:
                return self.send(500, {'error': repr(e)})
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, help='JSON overrides of the defaults')
    ap.add_argument('--print-topology', action='store_true', help='print the slots this host would get and exit')
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if args.config and args.config.exists():
        cfg.update(json.loads(args.config.read_text()))
    if args.print_topology:
        print(json.dumps(Topology(cfg).to_json(), indent=1))
        return
    if os.geteuid() != 0:
        raise SystemExit('slotd runs as root (docker; cgroups unless cgroup_mode none)')
    dm = Daemon(cfg)
    dm.setup_cgroups()
    dm.recover_holds()
    host, port = cfg['listen'].rsplit(':', 1)
    srv = ThreadingHTTPServer((host, int(port)), make_handler(dm))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=dm.archive_worker, daemon=True).start()
    with dm.lock:      # jobs that ended while slotd was down, or whose archive was interrupted
        for r in dm.db.execute("SELECT id FROM jobs WHERE archive_state IN ('pending', 'running')").fetchall():
            dm.archive_q.append(r['id'])

    def bye(sig, frm):
        dm.event(None, 'shutdown', 'signal %d; running jobs keep running' % sig)
        dm.stop.set()
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    dm.loop()
    srv.shutdown()


if __name__ == '__main__':
    main()
