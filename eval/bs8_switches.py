"""Typed, privilege-free launch options. No shell, option abbreviations or opaque strings."""
import json
import re

POSITIVE = set('''page-size scheduler-recv-interval num-continuous-decode-steps max-running-requests
max-queued-requests max-total-tokens max-prefill-tokens prefill-max-requests max-mamba-cache-size
cuda-graph-max-bs'''.split())
NONNEGATIVE = set('''prefill-decode-interval prefill-decode-interval-min-bs prefill-delayer-max-delay-passes
priority-scheduling-preemption-threshold'''.split())
FLAGS = set('''disable-overlap-schedule enable-mixed-chunk enable-dynamic-chunking enable-priority-scheduling
disable-priority-preemption schedule-low-priority-values-first disable-chunked-prefix-cache
enable-prefill-delayer disable-cuda-graph disable-radix-cache'''.split())
CHOICES = dict(schedule_policy='lpm random fcfs dfs-weight lof priority routing-key hrrn shortest-prefill-first',
               retraction_policy='length priority', attention_backend='fa3 flashinfer triton',
               decode_attention_backend='fa3 flashinfer triton', prefill_attention_backend='fa3 flashinfer triton',
               moe_runner_backend='auto triton flashinfer_cutlass flashinfer_trtllm')
WEIGHTS = set('SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_'+name for name in ('DEFAULT','NONE','DECODE','TARGET_VERIFY'))
ENV_BOOL = set('''SGLANG_SCHEDULER_SKIP_ALL_GATHER SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE
SGLANG_EXACT_CHUNK_FILL SGLANG_OPT_SM90_MOE_TP4 SGLANG_OPT_SM90_MOE_K34_NVLS_PUSH'''.split())


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate switch key')
    return result


def integer(raw, minimum=1):
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 9 or int(raw) < minimum:
        raise ValueError('Invalid scheduler integer')
    return int(raw)


def parse_args(argv):
    if not isinstance(argv, list) or any(type(a) is not str for a in argv):
        raise ValueError('Expected an argv array of strings')
    it = iter(argv)
    out = {}
    for arg in it:
        flag, sep, value = arg.partition('=')
        if not flag.startswith('--') or flag in out:
            raise ValueError('Missing or duplicate switch')
        key = flag[2:]
        if key in FLAGS and not sep:
            out[flag] = True
            continue
        if not sep:
            value = next(it, '')
        if key in POSITIVE or key in NONNEGATIVE:
            out[flag] = integer(value, 0 if key in NONNEGATIVE else 1)
        elif key == 'chunked-prefill-size':
            out[flag] = -1 if value == '-1' else integer(value)
        elif key in ('schedule-conservativeness', 'mem-fraction-static', 'mamba-full-memory-ratio'):
            if len(value) > 16 or not re.fullmatch(r'[0-9]*\.?[0-9]+', value) or float(value) <= 0:
                raise ValueError('Invalid scheduling fraction')
            if key != 'schedule-conservativeness' and float(value) > 1:
                raise ValueError('Invalid pool ratio')
            out[flag] = float(value)
        elif value in CHOICES.get(key.replace('-', '_'), '').split() and '_' not in key:
            out[flag] = value
        else:
            raise ValueError('Option outside scheduler or device dispatch interface')
    return out


def read(path, original):
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError('Missing or oversized switches')
    manifest = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(manifest, dict) or sorted(manifest) != ['environment', 'server_args']:
        raise ValueError('Invalid launcher fields')
    env = manifest['environment']
    if not isinstance(env, dict):
        raise ValueError('Invalid launch environment')
    for name, value in env.items():
        if type(value) is not str:
            raise ValueError('Expected string environment values')
        if name in WEIGHTS or name == 'SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES':
            integer(value, 0)
        elif name == 'SGLANG_SCHEDULER_MAX_RECV_PER_POLL':
            if value != '-1':
                integer(value)
        elif (name not in original and name not in ENV_BOOL) or value not in ('0','1'):
            raise ValueError('Environment outside scheduler or device dispatch interface')
    return env, parse_args(manifest['server_args'])
