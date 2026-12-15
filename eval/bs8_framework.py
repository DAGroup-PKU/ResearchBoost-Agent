"""Native grouped BS8 placement boundary and an example source-patch generator."""
import argparse
import ast
import difflib
from pathlib import Path
import textwrap

PACKAGE = Path('qwen35moe_bs8/sglang/python/sglang')
LOADER = PACKAGE / 'srt/layers/quantization/unquant.py'
MODEL = PACKAGE / 'srt/models/qwen3_5.py'

ROUTER = PACKAGE / 'srt/models/qwen2_moe.py'

CONTRACT = ('Submit framework, host orchestration or launch configuration revisions against the original tree. Device kernels, '
            'workload, scorer and external interfaces are fixed. Preserve full decode semantics '
            'including shared experts, reductions and the logical top-10 mixture. '
            'Unobserved effects or missing measurements are coverage gaps, not failed solutions.')
DEVICE_CONTRACT = (' When the target hardware extension is enabled, bs8_device.install(mlp, *banks) '
                   'at graph setup accepts zero or two rank-local BF16 operand tensors with the '
                   'same trailing dimensions as the local expert pair. bs8_device.port_rows(rank, n) '
                   'returns the physical gate-row addresses for n additional slots. Only measured '
                   'shapes are available. The operator has no access to scoring or workload data.')


class Unsupported(ValueError):
    """The revision cannot be verified at this device boundary."""


class Illegal(Unsupported):
    """Mutation of protected code or interfaces, distinct from a coverage gap."""


def rejection(exc):
    if isinstance(exc, Illegal):
        return 'invalid_candidate'
    if isinstance(exc, Incorrect):
        return 'incorrect_output'
    return 'unsupported'


class Incorrect(Unsupported):
    """A performed transfer or launch cannot preserve logical results."""


def _method(tree, path):
    name = 'process_weights_after_loading' if path == LOADER else 'prepare_before_cuda_graph_capture'
    choices = [fn for cls in tree.body if isinstance(cls, ast.ClassDef)
               and (path != LOADER or cls.name == 'UnquantizedFusedMoEMethod')
               for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name == name]
    if len(choices) > 1 and path == MODEL:
        choices = [fn for fn in choices if 'self.layers' in ast.unparse(fn)]
    if len(choices) != 1:
        raise Unsupported(f'Cannot identify the native {name} boundary')
    return choices[0]


def _start(method):
    return int(ast.get_docstring(method) is not None)


PROTECTED = {Path(name) for name in (
    'bench/bench.py', 'bench/bench.json', 'bench/force.py', 'bench/judge_stats.py', 'bench/tpot8.py',
    'task/prompts_visible.json', 'heldout/prompts_heldout.json', 'eval/bs8_cpu_worker.py',
    'eval/bs8_gpu_worker.py', 'gpu_unit/price_bs8_forward.py', 'pkg/bs8_device.py',
)} | {PACKAGE.parent / name for name in ('sitecustomize.py', 'usercustomize.py', 'bs8_device.py')}


def check_compilation(seed, tree, changed):
    """Check syntax and immutable device definitions in a confined compiler."""
    import json
    import subprocess
    import sys
    inputs = []
    size = 0
    for rel in changed:
        if rel.suffix not in ('.py', '.json'):
            continue  # No build command inferred from a host file extension.
        pair = []
        for folder in (seed, tree):
            path = folder/rel
            if not path.is_file():
                pair.append(None)
                continue
            size += path.stat().st_size
            if size > 16 << 20:
                raise Unsupported('Source inspection budget exceeded')
            try:
                pair.append(path.read_text(encoding='utf-8'))
            except UnicodeError as exc:
                raise Unsupported('Unobserved source encoding') from exc
        inputs.append((str(rel), *pair))
    if not inputs:
        return
    compiler = Path(__file__).resolve().parents[1]/'gpu_unit/bs8_placement.py'
    proc = subprocess.run([sys.executable, '-I', '-S', '-B', str(compiler), '--compile'],
                          input=json.dumps(inputs).encode(), env={}, close_fds=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
    if proc.returncode:
        raise RuntimeError('BS8 isolated compiler failed')
    result = json.loads(proc.stdout)
    if result.get('illegal'):
        raise Illegal(result['illegal'])
    if result.get('error'):
        raise Unsupported(result['error'])


def check_boundary(seed, tree):
    """Admission depends on the immutable partition, never an AST or method list."""
    if not all((seed/rel).is_file() for rel in (LOADER, MODEL, ROUTER, 'switches.json')):
        raise RuntimeError('Incomplete pinned seed')
    paths = set(p.relative_to(root) for root in (seed, tree) for p in root.rglob('*'))
    changed = []
    for rel in sorted(paths):
        a, b = seed/rel, tree/rel
        if a.is_symlink() or b.is_symlink():
            if not (a.is_symlink() and b.is_symlink() and a.readlink() == b.readlink()):
                raise Illegal('Changed symbolic link')
            continue
        if (a.is_dir() or not a.exists()) and (b.is_dir() or not b.exists()):
            continue
        if a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes():
            continue
        if rel == Path('switches.json'):
            import json
            from bs8_switches import read
            original = json.loads(a.read_bytes())['environment']
            try:
                updated = read(b, original)
            except (ValueError, RecursionError) as exc:
                raise Illegal('Unsafe or invalid launch options') from exc
            if updated != read(a, original):
                changed.append(rel)
            continue
        # Protect device artifacts and evaluation interfaces, not directories
        # named 'kernels' (which also contain Python and C++ orchestration).
        if (rel in PROTECTED or rel.suffix in ('.ptx', '.cubin', '.fatbin') or
                (rel.is_relative_to(PACKAGE/'kernels/jit/csrc') and rel.suffix in ('.cu', '.cuh'))):
            raise Illegal('Changed fixed device or evaluation artifact: ' + str(rel))
        changed.append(rel)
    check_compilation(seed, tree, changed)
    return changed


def example_patch(seed, order, dispatch=None):
    """Produce a real cumulative unified diff, not a simulator-side placement flag.

    `order` and `dispatch` are native Python list expressions indexed by physical
    row; use `bs_layer` for layer-dependent placement. Reordering gate rows at
    graph preparation avoids adding an unpriced dispatch kernel at every step.
    """
    blocks = {
        LOADER: f'''\
from sglang.srt.runtime_context import get_parallel as bs_parallel
import torch.distributed as bs_dist
bs_layer = layer.layer_id
bs_rank = bs_parallel().moe_ep_rank
bs_order = {order}
bs_local = torch.tensor(bs_order[64*bs_rank:64*bs_rank+64], dtype=torch.long, device=layer.w13_weight.device)
for bs_param in (layer.w13_weight, layer.w2_weight):
    bs_global = torch.empty((512, bs_param.shape[1], bs_param.shape[2]), dtype=bs_param.dtype, device=bs_param.device)
    bs_dist.all_gather_into_tensor(bs_global, bs_param.data, group=bs_parallel().moe_ep_group.device_group)
    bs_param.data.copy_(bs_global.index_select(0, bs_local))
    del bs_global
del bs_local
''',
        MODEL: f'''\
for bs_layer, bs_block in enumerate(self.layers):
    bs_gate = bs_block.mlp.gate.weight.data
    bs_order = {order if dispatch is None else dispatch}
    bs_ids = torch.tensor(bs_order, dtype=torch.long, device=bs_gate.device)
    bs_gate.copy_(bs_gate.index_select(0, bs_ids))
'''}
    diff = []
    for rel, block in blocks.items():
        text = (seed / rel).read_text()
        fn = _method(ast.parse(text), rel)
        pos = fn.body[_start(fn)].lineno - 1
        lines = text.splitlines(keepends=True)
        if rel == LOADER:
            pos = lines.index('        self._maybe_interleave_w13_for_fused_swiglu(layer)\n', pos) + 1
        indent = lines[pos][:len(lines[pos]) - len(lines[pos].lstrip())]
        new = lines[:pos] + [textwrap.indent(block, indent)] + lines[pos:]
        diff.extend(difflib.unified_diff(lines, ''.join(new).splitlines(keepends=True), f'a/{rel}', f'b/{rel}'))
    return ''.join(diff)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=Path)
    parser.add_argument('--order', default='[8*(i%64) + i//64 for i in range(512)]')
    args = parser.parse_args()
    print(example_patch(args.seed, args.order), end='')
