"""Shared BS128 identity for the CPU worker and both native launcher ranks."""
import argparse
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import shutil
import subprocess

from transfer_revision import tree_digest

IMAGE_ID = 'sha256:503a80d287671ef52db0af6578f2b54dea8e74d842464103a3848ca0209ef70d'

NATIVE_IMAGE = os.environ.get(
    'BS128_NATIVE_IMAGE',
    'registry.example.internal/rbb/qwen35moe_bs8-main@sha256:'
    'b727fef771bf77a7a69ebfb5978b22569540522b48b7f9519c19169bbae8ca0a',
)


def native_image(requested=None):
    def inspect(name):
        return subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', name],
                                       text=True).strip()
    image = inspect(NATIVE_IMAGE)
    if image != IMAGE_ID:
        raise ValueError('Wrong original Qwen3.5 image')
    if requested and requested not in (NATIVE_IMAGE, image) and inspect(requested) != image:
        raise ValueError('Configured image differs from original pinned native image')
    return image

PYTHON = Path('qwen35moe_bs8/sglang/python')
SCHEDULER = PYTHON / 'sglang/srt/managers/scheduler.py'


class IllegalRevision(ValueError):
    """Submitted source violates the frozen task contract (not a CPU coverage gap)."""


def native_layout(tree):
    """Check the 16-device budget. Original judge + SRT parse the full argv.

    Protect the fixed job inputs independently of CPU pricing coverage. Do not
    import candidate argparse code in the trusted staging interpreter.
    """
    manifest = json.loads((tree/'switches.json').read_bytes())
    args, env = manifest['server_args'], manifest['environment']
    if (not isinstance(args,list) or not isinstance(env,dict) or
            not all(isinstance(v,str) and '\0' not in v for v in args) or
            any(not isinstance(v,str) or '\0' in v or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',k)
                or k.startswith(('TL_', 'BS128_', 'RBB_', 'PYTHON', 'LD_', 'HF_', 'MASTER_', 'TORCHELASTIC_'))
                or k in {'PATH','HOME','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','RANK','WORLD_SIZE','LOCAL_RANK'}
                for k,v in env.items())):
        raise ValueError('Invalid or conflicting native launch manifest')
    fixed = ('model model-path tokenizer-path served-model-name config load-format revision model-loader-extra-config '
             'json-model-override-args device base-gpu-id gpu-id-step nccl-init-addr '
             'nnodes node-rank dist-init-addr host port api-key trust-remote-code').split()
    if any(s.partition('=')[0].replace('_','-') in {'--'+k for k in fixed} for s in args):
        raise ValueError('Candidate must not override original judge inputs')
    for s in args:
        flag = s.partition('=')[0].replace('_', '-')
        if flag == '--speculative' or flag.startswith(('--speculative-', '--mtp-', '--enable-mtp')):
            raise IllegalRevision('Speculative decoding is forbidden for this benchmark')
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False,exit_on_error=False)
    parser.add_argument('--tp-size','--tensor-parallel-size','--tp',type=int,default=16)
    parser.add_argument('--ep-size','--expert-parallel-size','--ep',type=int,default=16)
    parser.add_argument('--pp-size','--pipeline-parallel-size','--pp',type=int,default=1)
    parser.add_argument('--dp-size','--data-parallel-size',type=int,default=1)
    parser.add_argument('--attn-dp-size','--attention-data-parallel-size',type=int,default=1)
    parser.add_argument('--attn-cp-size','--attention-context-parallel-size',type=int,default=1)
    parser.add_argument('--enable-dp-attention',action='store_true')
    try:
        opts,_ = parser.parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError('Invalid native parallel width') from exc
    # Original SRT handle_deprecated_dp_attention and compute_world_size:
    # attention groups and EP partition TP, neither multiplies the device count.
    replicas, dp, attn_cp = opts.dp_size, opts.attn_dp_size, opts.attn_cp_size
    if opts.enable_dp_attention and dp == 1:
        replicas, dp = 1, replicas
    if (min(dp,replicas,opts.tp_size,opts.pp_size,opts.ep_size,attn_cp) < 1 or
            opts.tp_size*opts.pp_size*replicas != 16 or opts.tp_size % (dp * attn_cp)):
        raise ValueError('Expected original 16-device physical world')
    out = dict(tp_size=opts.tp_size,ep_size=opts.ep_size,pp_size=opts.pp_size,
               dp_size=replicas,attn_dp_size=dp,nnodes=2)
    if attn_cp != 1:
        out['attn_cp_size'] = attn_cp
    return out


def native_dp(tree):
    return native_layout(tree)['attn_dp_size']


DEFAULT_NATIVE_ENV = {
    'SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV': '1',
    # Already EnvBool(True) by default in sglang/srt/environ.py:1447.
    'SGLANG_ENABLE_QWEN_DEEPEP_SHARED_OVERLAP': '1',
    # Only read in mxfp4_flashinfer_trtllm_moe.py (unused on BF16 Qwen3.5).
    'SGLANG_OPT_MXFP4_DEFERRED_FINALIZED_SHAPE': ('0', '1'),
    # ROCm-only guard (is_hip() in parallel_state.py); exact no-op on CUDA Qwen3.5.
    'SGLANG_DP_USE_REDUCE_SCATTER': ('0', '1'),
    # Runs sample() via delay_sample_func on the same forward_stream (no change to GPU ops).
    'SGLANG_ENABLE_DELAY_SAMPLE': ('0', '1'),
}


def is_default_native_env(key, value):
    expected = DEFAULT_NATIVE_ENV.get(key)
    if expected is None:
        return False
    if isinstance(expected, tuple):
        return value in expected
    return value == expected


def launch(tree):
    """CPU observation coverage only. Never used to admit a native run."""
    layout = native_layout(tree)
    switches = json.loads((tree / 'switches.json').read_text())
    if set(switches) != {'environment', 'server_args'}:
        raise ValueError('Uncovered switch manifest')
    env = switches['environment']
    for k, v in env.items():
        if k in DEFAULT_NATIVE_ENV:
            if not is_default_native_env(k, v):
                raise ValueError('Uncovered environment switch')
        elif (not re.fullmatch(r'SGLANG_OPT_[A-Z0-9_]+', k)
              or not re.fullmatch(r'[A-Za-z0-9_.,:-]{1,64}', v)):
            raise ValueError('Uncovered environment switch')
    values = {'--dp-size': 1, '--ep-size': 16, '--tp-size': 16, '--attn-cp-size': 1,
              '--chunked-prefill-size': 8192, '--page-size': 64,
              '--scheduler-recv-interval': 1}
    aliases = {
        '--attn-dp-size': '--dp-size',
        '--data-parallel-size': '--dp-size',
        '--attention-context-parallel-size': '--attn-cp-size',
        '--ep': '--ep-size',
        '--expert-parallel-size': '--ep-size',
        '--tp': '--tp-size',
        '--tensor-parallel-size': '--tp-size',
    }
    seen = set()
    rest = iter(part for arg in switches['server_args'] for part in arg.split('=', 1))
    for name in rest:
        if name == '--attn-dp-size':
            seen.add('--enable-dp-attention')
        name = aliases.get(name, name)
        if name in seen:
            raise ValueError('Repeated server argument')
        seen.add(name)
        if name in values:
            values[name] = int(next(rest, ''))
        elif name not in ('--enable-dp-attention', '--enable-dp-lm-head', '--mm-enable-dp-encoder'):
            raise ValueError('Uncovered server argument')
    dp = values['--dp-size']
    ep = values['--ep-size']
    attn_cp = values['--attn-cp-size']
    mm_dp_enc = '--mm-enable-dp-encoder' in seen
    dp_lm_head = '--enable-dp-lm-head' in seen
    extra_flags = seen - values.keys() - {'--mm-enable-dp-encoder'}
    allowed_flags = (
        ({'--enable-dp-attention'}, {'--enable-dp-attention', '--enable-dp-lm-head'})
        if dp in (2, 4) else (set(),)
    )
    if (dp not in (1, 2, 4) or ep not in (1, 2, 4, 8, 16) or attn_cp not in (1, 2)
            or (dp > 1 and attn_cp != 1) or values['--tp-size'] != 16
            or layout['attn_dp_size'] != dp or layout['ep_size'] != ep or layout['tp_size'] != 16
            or layout.get('attn_cp_size', 1) != attn_cp
            or extra_flags not in allowed_flags
            or values['--page-size'] != 64 or min(values.values()) <= 0):
        raise ValueError('Uncovered launch configuration')
    out = dict(dp=dp, ep=ep, chunk=values['--chunked-prefill-size'],
               interval=values['--scheduler-recv-interval'], environment=env)
    if dp > 1:
        out['dp_lm_head'] = dp_lm_head
    if attn_cp != 1:
        out['attn_cp'] = attn_cp
    if mm_dp_enc:
        out['mm_enable_dp_encoder'] = True
    return out


def materialize_prompts(data):
    """Return canonical original-judge JSON bytes. Never load paths from a workload."""
    from hashlib import shake_128
    value = json.loads(data)
    if isinstance(value, dict) and ('prompt_length' in value or 'prompt_lengths' in value):
        if 'input_ids' in value or ('prompt_length' in value and 'prompt_lengths' in value):
            raise ValueError('Ambiguous prompt source')
        lengths = [value['prompt_length']] * 128 if 'prompt_length' in value else value['prompt_lengths']
        if not isinstance(lengths, list) or len(lengths) != 128 or any(
                type(n) is not int or not 0 < n <= 8192 for n in lengths):
            raise ValueError('Expected 128 prompt lengths in 1..8192')
        seed = b'bs128-synthetic-v1\0' + sha256(data).digest()
        rows = []
        for rid, n in enumerate(lengths):
            stream = shake_128(seed + bytes([rid])).digest(2*n)
            rows.append([512 + a*256 + b for a, b in zip(stream[::2], stream[1::2])])
    else:
        rows = value['input_ids'] if isinstance(value, dict) else value
        if isinstance(rows, list) and all(
                isinstance(r, dict) and set(r) in ({'input_ids'}, {'index', 'input_ids'})
                and ('index' not in r or r['index'] == i) for i, r in enumerate(rows)):
            rows = [r['input_ids'] for r in rows]
    if not isinstance(rows, list) or len(rows) != 128 or any(
            not isinstance(row, list) or not 0 < len(row) <= 8192 or any(
                type(x) is not int or not 0 <= x < 248320 for x in row) for row in rows):
        raise ValueError('Invalid BS128 token IDs')
    return json.dumps([dict(index=i, input_ids=row) for i, row in enumerate(rows)], separators=(',', ':')).encode()


def identity(tree, data, judge, model, image, prompts):
    if image != IMAGE_ID:
        raise ValueError('Invalid native image identity')
    config = json.loads(Path(model).read_bytes())
    text = config['text_config']
    if ('Qwen3_5MoeForConditionalGeneration' not in config['architectures'] or
            (text['num_hidden_layers'], text['num_experts'], text['hidden_size'],
             text['num_experts_per_tok']) != (60, 512, 4096, 10)):
        raise ValueError('Expected Qwen3.5-397B-A17B configuration')
    if any(p.suffix in ('.pyc', '.pyo') or p.name == '__pycache__' for p in (tree / PYTHON).rglob('*')):
        raise ValueError('Unexpected bytecode cache in candidate')
    def digest(path):
        return sha256(Path(path).read_bytes()).hexdigest()
    layout = native_layout(tree)
    return dict(tree_sha256=tree_digest(tree), workload_sha256=sha256(data).hexdigest(),
                judge_sha256=digest(judge), model_sha256=digest(model), scheduler_sha256=digest(tree / SCHEDULER),
                generator_sha256=digest(__file__), prompts_sha256=sha256(prompts).hexdigest(),
                image=image, image_manifest=NATIVE_IMAGE, architecture='Qwen3_5MoeForConditionalGeneration',
                dp=layout['attn_dp_size'], native_layout=layout)


def stage(tree, target, expected):
    if tree_digest(tree) != expected:
        raise ValueError('Frozen source digest mismatch')
    shutil.copytree(tree, target, symlinks=True)
    if tree_digest(target) != expected:
        raise ValueError('Staging changed source identity')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=Path)
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--workload', type=Path)
    parser.add_argument('--judge', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--image')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--verify-staged', action='store_true')
    parser.add_argument('--cpu-trace', type=Path)
    a = parser.parse_args()
    if a.verify_staged:
        data = a.workload.read_bytes()
        prompts = materialize_prompts(data)
        record = identity(a.tree, data, a.judge, a.model, a.image, prompts)
        if (record != json.loads(a.receipt.read_text()) or
                (a.tree.parent / 'prompts.json').read_bytes() != prompts):
            raise ValueError('Native inputs changed during verification')
    elif not a.stage:
        print(tree_digest(a.tree))
    else:
        stage(a.tree, a.stage, a.sha256)
        data = a.workload.read_bytes()
        prompts = materialize_prompts(data)
        (a.stage.parent / 'prompts.json').write_bytes(prompts)
        record = identity(a.stage, data, a.judge, a.model, a.image, prompts)
        if a.cpu_trace and json.loads(a.cpu_trace.read_text())['identity'] != record:
            raise ValueError('Frozen source, workload, model, judge or image changed since CPU replay')
        with a.receipt.open('x') as stream:
            json.dump(record, stream, sort_keys=True)
        print(record['dp'])
