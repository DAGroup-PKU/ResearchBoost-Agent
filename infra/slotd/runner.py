#!/usr/bin/python3.12
"""runner.py <attempt dir>: run one attempt of a slotd job, detached from slotd (its own session), so that the job
keeps running when slotd restarts.

Reads launch.json (written by slotd): joins the slot's cgroups (cpuset + cpu,cpuacct) first, so that the command and
everything it starts on the host stay on the slot's CPUs and memory nodes; records what it sees (runner.json); runs
the command in its own process group with output to output.log; stops it on SIGTERM (cancel) or at the timeout
(SIGTERM to the group, SIGKILL after kill_grace_s); then kills what is left of the group, removes the containers
labelled slotd.job=<job> (after saving their docker inspect), resets the GPU clocks of its slot (a profiler killed
mid-run leaves them locked) and writes exit.json last, atomically. slotd treats a
runner that ended without exit.json as LOST.
Pod mode (11-23, slotd cgroup_mode none / gpu_hold): no cgroups; the runner takes the slot's CPUs as its CPU affinity
(the command inherits it), and before anything else takes its GPUs from the host's keepalive (gpuhold.py: markers +
the operator's stop script, then waits until they are quiet), giving them back at the very end, after its containers
are gone. GPUs it cannot take: exit gpu_hold.fail_exit (75 by default), nothing started.
"""
import json
import os
import pwd
import signal
import subprocess
import sys
import time
from pathlib import Path


def write_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def view():
    out = {}
    try:
        status = Path('/proc/self/status').read_text()
    except OSError:              # not Linux (the tests on a Mac)
        return out
    for line in status.splitlines():
        if line.startswith(('Cpus_allowed_list', 'Mems_allowed_list')):
            k, v = line.split(':', 1)
            out[k] = v.strip()
    return out


def starttime(pid):
    """Field 22 of /proc/<pid>/stat (as slotd's proc_starttime), None if gone, a zombie, or not Linux."""
    try:
        text = Path('/proc/%d/stat' % pid).read_text()
    except OSError:
        return None
    fields = text[text.rindex(')') + 2:].split()
    return None if fields[0] == 'Z' else fields[19]


def gpu_procs_counter(bus):
    """procs_on(gpus) for gpuhold's settle check: compute processes on these GPUs now (nvidia-smi)."""
    def count(gpus):
        try:
            r = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_bus_id,pid', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return 1
        if r.returncode:
            return 1
        n = 0
        for line in r.stdout.strip().splitlines():
            b = line.split(',')[0].strip().upper()[-12:]
            if bus.get(b) in gpus:
                n += 1
        return n
    return count


def main():
    d = Path(sys.argv[1])
    L = json.loads((d / 'launch.json').read_text())
    t0 = time.time()
    for root in L.get('cgroup_roots') or []:
        Path(root, L['cgroup'], 'cgroup.procs').write_text(str(os.getpid()))
    if L.get('affinity') and hasattr(os, 'sched_setaffinity'):
        try:
            os.sched_setaffinity(0, set(L['affinity']))  # cgroup_mode none: the command and its children inherit it
        except OSError as e:     # the slot's CPUs are outside the cpuset slotd runs in: nothing is started
            (d / 'output.log').open('ab').write(('[runner] cannot use the slot CPUs %s (outside this process\'s '
                                                  'cpuset?): %r\n' % (L['env'].get('SLOTD_CPUS'), e)).encode())
            write_json(d / 'exit.json', {'exit_code': 126, 'reason': 'exited', 'started': t0, 'ended': time.time(),
                                         'error': 'CPU affinity: %r' % e})
            return
    seen = view()
    exp = L['expected_view']
    write_json(d / 'runner.json', {'pid': os.getpid(), 'start': t0, 'view': seen,
                                   'view_ok': all(seen.get(k) == v for k, v in exp.items())})
    stop = {'why': None}

    def on_signal(sig, frm):
        stop['why'] = stop['why'] or 'cancelled'
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    out = open(d / 'output.log', 'ab', buffering=0)
    holds = None
    if L.get('hold'):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gpuhold
        H = L['hold']
        holds = gpuhold.Holds(H['cfg'], H['state_dir'], H['events'],
                              log=lambda m: out.write(('[runner %s] %s\n' % (time.strftime('%F %T %Z'), m)).encode()))
        try:
            got = holds.acquire(H['gpus'], L['job'], L['attempt'], gpu_procs_counter(H['bus']), strict=H.get('strict', False))
            out.write(('[runner %s] GPUs %s taken from the keepalive\n' % (time.strftime('%F %T %Z'), got)).encode())
        except gpuhold.HoldError as e:
            out.write(('[runner %s] cannot take GPUs %s: %s\n' % (time.strftime('%F %T %Z'), H['gpus'], e)).encode())
            write_json(d / 'exit.json', {'exit_code': H['cfg'].get('fail_exit', 75), 'reason': 'exited', 'started': t0,
                                         'ended': time.time(), 'error': 'gpu hold: %s' % e})
            return
        if stop['why']:
            holds.release(L['job'], L['attempt'], reason='cancelled while taking the GPUs')
            write_json(d / 'exit.json', {'exit_code': 143, 'reason': stop['why'], 'started': t0, 'ended': time.time()})
            return

    if L.get('env_inherit', True):
        env = dict(os.environ)
    else:                        # pod mode: nothing of the host's environment is read or passed on
        env = {'PATH': '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin', 'LANG': 'C.UTF-8'}
    if not env.get('HOME'):  # systemd gives a root service no HOME: git then ignores safe.directory, etc.
        env['HOME'] = pwd.getpwuid(os.getuid()).pw_dir
    env.update(L['env'])
    out.write(('[runner %s] start attempt %d: %s\n' % (time.strftime('%F %T %Z'), L['attempt'],
                                                       ' '.join(L['argv']))).encode())
    try:
        child = subprocess.Popen(L['argv'], cwd=L['cwd'], env=env, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as e:
        out.write(('[runner] cannot start: %r\n' % e).encode())
        if holds:
            holds.release(L['job'], L['attempt'], reason='the command could not start')
        write_json(d / 'exit.json', {'exit_code': 127, 'reason': 'exited', 'started': t0, 'ended': time.time(),
                                     'error': repr(e)})
        return
    # the start time makes the pgid checkable later: slotd kills a LOST job's group only if it is still this process
    # (after a pod restart the number may belong to anyone else)
    write_json(d / 'child.json', {'pid': child.pid, 'pgid': child.pid, 'starttime': starttime(child.pid)})
    deadline = t0 + L['timeout_s'] if L.get('timeout_s') else None
    rc = None
    while rc is None:
        try:
            rc = child.wait(timeout=1)
            break
        except subprocess.TimeoutExpired:
            pass
        if deadline and time.time() > deadline and not stop['why']:
            stop['why'] = 'timeout'
        if stop['why']:
            out.write(('[runner %s] %s: SIGTERM to the process group\n' % (time.strftime('%F %T %Z'),
                                                                          stop['why'])).encode())
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                rc = child.wait(timeout=L.get('kill_grace_s', 60))
            except subprocess.TimeoutExpired:
                out.write(b'[runner] still running after the grace period: SIGKILL\n')
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = child.wait()
    try:
        os.killpg(child.pid, signal.SIGKILL)       # whatever the command left behind in its group
    except ProcessLookupError:
        pass
    # containers of this job (docker run of a container job, or a Compose service with the slot override)
    try:
        flt = ['docker', 'ps', '-aq', '--no-trunc', '--filter', 'label=slotd.job=%d' % L['job']]
        if (L.get('env') or {}).get('SLOTD_STATE_DIR'):
            flt += ['--filter', 'label=slotd.state_dir=%s' % L['env']['SLOTD_STATE_DIR']]
        ids = subprocess.run(flt, capture_output=True, text=True).stdout.split()
    except OSError:
        ids = []
    if ids:
        (d / 'containers').mkdir(exist_ok=True)
        projects = set()
        for cid in ids:
            ins = subprocess.run(['docker', 'inspect', cid], capture_output=True, text=True).stdout
            (d / 'containers' / ('%s.json' % cid[:12])).write_text(ins)
            try:
                c = json.loads(ins)[0]
                labels = (c.get('Config') or {}).get('Labels') or {}
                # only a container Compose created (container-number is set at creation; an image built by Compose
                # carries the project label too, and slotd's own docker run of such an image must not take the
                # project's other containers with it)
                if (labels.get('com.docker.compose.project') and 'com.docker.compose.container-number' in labels
                        and not c.get('Name', '').lstrip('/').startswith('slotd-j')):
                    projects.add(labels['com.docker.compose.project'])
            except (ValueError, IndexError, AttributeError):
                pass
        # the rest of a Compose project whose main service was the job's (sidecars, asset services, its network):
        # a launcher killed mid-run (cancel, timeout) leaves them behind. Exclude any container explicitly tagged
        # with a different slotd.state_dir or slotd.job so project-name collisions across instances stay isolated.
        want_sdir = (L.get('env') or {}).get('SLOTD_STATE_DIR') or ''
        want_job = str(L['job'])
        safe_net_projects = set(projects)
        for p in sorted(projects):
            more = subprocess.run(['docker', 'ps', '-aq', '--no-trunc', '--filter', 'label=com.docker.compose.project=%s' % p],
                                  capture_output=True, text=True).stdout.split()
            for c in more:
                if c in ids:
                    continue
                try:
                    c_info = json.loads(subprocess.run(['docker', 'inspect', c], capture_output=True, text=True).stdout)[0]
                    c_lbl = (c_info.get('Config') or {}).get('Labels') or {}
                except (ValueError, IndexError, AttributeError, OSError):
                    c_lbl = {}
                c_sdir = c_lbl.get('slotd.state_dir') or ''
                c_job = c_lbl.get('slotd.job') or ''
                if (want_sdir and c_sdir and c_sdir != want_sdir) or (c_job and c_job != want_job):
                    safe_net_projects.discard(p)
                    continue
                ids.append(c)
        subprocess.run(['docker', 'rm', '-f'] + ids, capture_output=True, timeout=300)
        for p in sorted(safe_net_projects):
            nets = subprocess.run(['docker', 'network', 'ls', '-q', '--filter', 'label=com.docker.compose.project=%s' % p],
                                  capture_output=True, text=True).stdout.split()
            if nets:
                subprocess.run(['docker', 'network', 'rm'] + nets, capture_output=True, timeout=120)
        out.write(('[runner] removed containers %s%s\n' % (' '.join(c[:12] for c in ids),
                                                          ' (Compose projects %s)' % ', '.join(sorted(projects))
                                                          if projects else '')).encode())
    # the GPU clocks, before the slot is handed on (slotd config clock_reset): a profiler killed mid-run leaves them
    # locked to base
    gpus = (L.get('env') or {}).get('CUDA_VISIBLE_DEVICES')
    reset = L.get('clock_reset')
    if gpus and reset:
        if not Path(reset[0]).exists():
            out.write(('[runner] GPU clock reset skipped: %s not found\n' % reset[0]).encode())
        else:
            try:
                r = subprocess.run(reset, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus), capture_output=True,
                                   text=True, timeout=120)
                out.write(('[runner] GPU clocks reset on GPUs %s (exit %d)\n' % (gpus, r.returncode)).encode())
            except (OSError, subprocess.TimeoutExpired) as e:
                out.write(('[runner] GPU clock reset failed: %r\n' % e).encode())
    if holds:        # after the containers are gone: the keepalive may come back now
        try:
            got = holds.release(L['job'], L['attempt'])
            out.write(('[runner %s] GPUs %s given back to the keepalive\n' % (time.strftime('%F %T %Z'), got)).encode())
        except Exception as e:      # never lose exit.json; slotd's recovery gives them back from the ledger
            out.write(('[runner] giving the GPUs back failed: %r\n' % e).encode())
    t1 = time.time()
    code = rc if rc >= 0 else 128 - rc
    out.write(('[runner %s] end: exit %d (%s) after %.0f s\n' % (time.strftime('%F %T %Z'), code,
                                                                stop['why'] or 'exited', t1 - t0)).encode())
    write_json(d / 'exit.json', {'exit_code': code, 'signal': -rc if rc < 0 else None,
                                 'reason': stop['why'] or 'exited', 'started': t0, 'ended': t1})


if __name__ == '__main__':
    main()
