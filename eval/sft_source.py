"""Stage the entire submission without importing or rewriting proposal Python."""
import ast
from difflib import SequenceMatcher
import json
import shutil
from pathlib import Path

from transfer_revision import tree_digest


CORE = Path('moe_sft/Megatron-LM/megatron/core')
PIPELINE = CORE / 'pipeline_parallel/schedules.py'
BUCKETS = CORE / 'distributed/param_and_grad_buffer.py'
DDP = CORE / 'distributed/distributed_data_parallel.py'
MOE = CORE / 'transformer/moe/moe_layer.py'
OFFLOAD = CORE / 'optimizer/cpu_offloading/hybrid_optimizer.py'
GROUPED_MM = CORE / 'extensions/torch_grouped_mm.py'
FAST_CONV = Path('moe_sft/slime/slime_plugins/models/fast_conv1d_cp.py')


class IllegalRevision(ValueError):
    """Positive evidence of a protected asset or invocation change."""


class IncorrectWork(ValueError):
    """A required training dependency or result was demonstrably lost."""


class UnsupportedRevision(ValueError):
    """Missing observer coverage; not evidence of an illegal revision."""


def require(condition):
    if not condition:
        raise UnsupportedRevision('Unmodeled SFT launcher effect')


def _fixed_args(args):
    # Only a coverage check for the CPU dispatch adapter. Preserve each
    # option's operands and repeated occurrences but allow independent groups
    # to move. Never ignore unknown settings just because argparse would.
    groups = {}
    for token in args:
        if token.startswith('--'):
            key, sep, value = token.partition('=')
            values = [value] if sep else []
            groups.setdefault(key, []).append(values)
        else:
            require(groups and not token.startswith('-'))
            values.append(token)
    # The values below are passed to the real mesh's dispatch_settings, not
    # translated to a seed policy. Primitives without matched profiles fail
    # closed during independent pricing.
    for key in ('--recompute-granularity', '--recompute-method', '--recompute-num-layers',
                '--decoder-first-pipeline-num-layers', '--decoder-last-pipeline-num-layers',
                '--num-layers-per-virtual-pipeline-stage',
                '--moe-flex-dispatcher-num-sms', '--optimizer-offload-fraction',
                '--manual-gc-interval'):
        require(all(len(values) == 1 for values in groups.pop(key, [])))
    for key in ('--recompute-modules', '--cp-comm-type'):
        require(all(values for values in groups.pop(key, [])))
    for key in ('--overlap-grad-reduce', '--overlap-param-gather', '--grad-reduce-in-bf16',
                '--optimizer-cpu-offload', '--overlap-cpu-optimizer-d2h-h2d',
                '--use-precision-aware-optimizer', '--moe-permute-fusion',
                '--no-pin-cpu-grads', '--no-pin-cpu-params', '--recompute-loss-function',
                '--no-overlap-p2p-communication'):
        require(all(not values for values in groups.pop(key, [])))
    return groups


def _recompute_granularity(args):
    # Matches the native launcher default in sft_submission.dispatch_settings().
    granularity = 'full'
    i = 0
    while i < len(args):
        token = args[i]
        if token == '--recompute-granularity' and i + 1 < len(args):
            granularity = args[i + 1]
            i += 2
            continue
        if token.startswith('--recompute-granularity='):
            granularity = token.partition('=')[2]
        i += 1
    return granularity


import re


def _env_name_referenced(name, changed_py):
    if name.encode() in changed_py:
        return True
    # Also recognize f-string templates in changed Python files such as
    # f"SLIME_RECOMPUTE_MOE_STAGE{pp_rank}_KEEP_EVERY" for SLIME_RECOMPUTE_MOE_STAGE1_KEEP_EVERY.
    if not re.search(r'\d+', name):
        return False
    parts = re.split(r'\d+', name)
    pattern = b''.join(
        re.escape(part.encode()) + (rb'\{[^}\n]{1,40}\}' if idx < len(parts) - 1 else b'')
        for idx, part in enumerate(parts)
    )
    return re.search(pattern, changed_py) is not None


def _changed_python_source(tree, seed):
    chunks = []
    for path, _, after in differences(tree, seed):
        if path.suffix == '.py' and after is not None:
            chunks.append(after)
    return b'\n'.join(chunks)


def settings_for(tree):
    path = tree / 'switches.json'
    if path.is_symlink():
        raise IllegalRevision('Launcher manifest redirection')
    if not path.is_file() or path.stat().st_size > 16384:
        raise UnsupportedRevision('Missing or oversized launcher manifest')
    settings = json.loads(path.read_bytes())
    env, args = settings['environment'], settings['train_args']
    if (not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values())
            or not isinstance(args, list) or not all(isinstance(v, str) for v in args)):
        raise IllegalRevision('Invalid launcher arguments')
    if any(k.startswith(('TRANSFER_LAW_', 'SLIME_WITNESS_')) or k in
           {'PATH', 'HOME', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'PYTHONPATH', 'WITNESS_NODE',
            'PYTHONHOME', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'LD_AUDIT', 'TMPDIR', 'TMP', 'TEMP', 'ASSETS',
            'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR'} for k in env):
        raise IllegalRevision('Launcher or observer override')
    # The original judge falls back to megatron_args if train_args is empty.
    # Never admit a second invocation that the CPU and witness would not see.
    if not args and settings.get('megatron_args'):
        raise IllegalRevision('Alternate launcher arguments')
    fixed = {'--hf-checkpoint', '--ref-load', '--load', '--prompt-data', '--input-key', '--loss-type',
             '--loss-mask-type', '--global-batch-size', '--rollout-batch-size', '--num-rollout', '--lr',
             '--lr-decay-style', '--weight-decay', '--adam-beta1', '--adam-beta2', '--seed', '--rollout-seed',
             '--moe-aux-loss-coeff', '--optimizer', '--adam-eps', '--attention-dropout', '--hidden-dropout',
             '--num-layers', '--hidden-size', '--num-attention-heads', '--num-experts', '--moe-router-topk',
             '--rollout-function-path', '--max-tokens-per-gpu', '--fp16', '--fp8', '--attention-backend'}
    if any(arg.partition('=')[0] in fixed for arg in args):
        raise IllegalRevision('Fixed workload override')
    return settings


def checked_settings(tree, seed):
    settings, initial = settings_for(tree), settings_for(seed)
    require(type(settings) is dict and settings.keys() == initial.keys())
    for key in initial.keys() - {'train_args', 'environment'}:
        require(settings[key] == initial[key])
    if settings['train_args'] != initial['train_args']:
        require(_fixed_args(settings['train_args']) == _fixed_args(initial['train_args']))
    env, original = settings['environment'], initial['environment']
    require(type(env) is dict)
    # GDN-internal policies are inside a single calibrated kernel under selective
    # recomputation, but are inert when full layer recomputation is enabled.
    every = 'SLIME_RECOMPUTE_MOE_EVERY'
    gdn = 'SLIME_RECOMPUTE_GDN'
    omp = 'OMP_NUM_THREADS'
    reserved_slime = {
        'SLIME_FAST_CONV1D_CP', 'SLIME_TORCH_GROUPED_MM', 'SLIME_RECOMPUTE_GDN',
        'SLIME_RECOMPUTE_GDN_EVERY', 'SLIME_RECOMPUTE_MOE_EVERY',
        'SLIME_SKIP_INTERSTEP_EMPTY_CACHE', 'SLIME_GDN_SEP_IN_PROJ',
    }
    full_recompute = _recompute_granularity(settings['train_args']) == 'full'
    changed_py = None
    for name in env.keys() | original.keys():
        if name == every:
            if name in env:
                require(type(env[name]) is str and env[name] in {str(i) for i in range(49)})
        elif name == gdn:
            if full_recompute:
                if name in env:
                    require(type(env[name]) is str and env[name] in ('0', '1'))
            else:
                require(name in env and name in original and env[name] == original[name])
        elif name == 'SLIME_SKIP_INTERSTEP_EMPTY_CACHE':
            if name in env:
                require(type(env[name]) is str and env[name] in ('0', '1'))
        elif name == omp:
            if name in env:
                require(type(env[name]) is str and env[name].isdigit() and 1 <= int(env[name]) <= 192)
        elif name in env and name in original and env[name] == original[name]:
            continue
        elif name.startswith('SLIME_') and name not in original and name not in reserved_slime:
            if changed_py is None:
                changed_py = _changed_python_source(tree, seed)
            require(name in env and type(env[name]) is str and _env_name_referenced(name, changed_py))
        else:
            require(False)
    return settings


def _files(root):
    return {p.relative_to(root) for p in root.rglob('*') if p.is_symlink() or p.is_file()}


def differences(tree, seed):
    for path in sorted(_files(tree) | _files(seed)):
        src, ref = tree / path, seed / path
        def contents(file):
            if file.is_symlink():
                return file.readlink().as_posix().encode()
            return file.read_bytes() if file.is_file() else None
        before, after = contents(ref), contents(src)
        if before == after and ref.is_symlink() == src.is_symlink():
            continue
        # Pin specific implementations from the original checkout. Neither a
        # language suffix nor a directory named 'kernels' identifies a device
        # primitive. New native helpers need coverage, not a source veto.
        if before is not None and (path in (GROUPED_MM, FAST_CONV,
                CORE / 'transformer/custom_layers/batch_invariant_kernels.py',
                CORE / 'ssm/ops/causal_conv1d_triton.py',
                Path('moe_sft/slime/slime/backends/megatron_utils/alignment/deterministic_route_kernels.py'),
                Path('moe_sft/slime/slime/backends/megatron_utils/kernels/fp8_kernel.py'))
                or (path.parent == CORE / 'fusions' and path.name.startswith('fused_'))):
            raise IllegalRevision(f'Protected kernel: {path}')
        if path.parent in (Path('.'), CORE.parents[1], Path('moe_sft/slime')) and path.name in (
                'sitecustomize.py', 'usercustomize.py', 'sitecustomize.pyc', 'usercustomize.pyc'):
            raise IllegalRevision(f'Interpreter startup override: {path}')
        yield path, before, after


def _docstring_lines(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def edit_footprint(tree, seed):
    """Probe changed intervals at runtime. A miss is a coverage gap, not a veto."""
    edits = {}
    for path, before, after in differences(tree, seed):
        if path == Path('switches.json'):
            continue
        if path.suffix != '.py' or after is None or (tree / path).is_symlink() or (seed / path).is_symlink():
            raise UnsupportedRevision(f'No execution probe for {path}')
        old, new = (before or b'').splitlines(), after.splitlines()
        old_doc, new_doc = _docstring_lines(before or b''), _docstring_lines(after)
        def active(lines, start_idx, end_idx, doc_lines):
            return [
                idx + 1 for idx in range(start_idx, end_idx)
                if (idx + 1) not in doc_lines
                and lines[idx].strip()
                and not lines[idx].lstrip().startswith(b'#')
            ]
        ranges = []
        for op, i, j, a, b in SequenceMatcher(None, old, new).get_opcodes():
            if op == 'equal':
                continue
            old_active = active(old, i, j, old_doc)
            new_active = active(new, a, b, new_doc)
            if not old_active and not new_active:
                continue
            # A deletion needs evidence at the join where work was removed.
            if new_active:
                ranges.append([new_active[0], new_active[-1]])
            else:
                ranges.append([max(1, a), a+1])
        if ranges:
            edits['/seed/' + path.as_posix()] = dict(intervals=ranges, added=before is None)
    return edits


def stage_candidate(tree, seed, destination, digest, seed_digest):
    if tree_digest(seed) != seed_digest:
        raise RuntimeError('Trusted SFT seed drift')
    shutil.copytree(tree, destination, symlinks=True)
    if tree_digest(destination) != digest:
        raise IllegalRevision('Staged tree mismatch')
    settings, initial = settings_for(destination), settings_for(seed)
    for name in ('SLIME_FAST_CONV1D_CP', 'SLIME_TORCH_GROUPED_MM'):
        if settings['environment'].get(name) != initial['environment'].get(name):
            raise IllegalRevision(f'Protected kernel selection: {name}')
    for _ in differences(destination, seed):
        pass
