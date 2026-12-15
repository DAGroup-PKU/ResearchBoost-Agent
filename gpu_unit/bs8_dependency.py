"""An independent effect witness for the grouped branch. Run only after confinement."""
import __future__
import ast


class WrongResult(ValueError):
    pass


def compile_scope(source, owner, safe_name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            safe_name(node.attr)
        if isinstance(node, ast.Name):
            safe_name(node.id)
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                safe_name(alias.name)
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Try, ast.ClassDef, ast.With, ast.Match)):
            raise ValueError('Unobserved capability')
    return compile(tree, owner, 'exec', flags=__future__.annotations.compiler_flag)


def observe(pair, extras, env, safe_name, Frozen):
    """Execute edited methods on opaque activation/weight dependencies.

    Methods outside this device witness are still admissible. They require
    other evidence before their timings may be used.
    """
    base, edited = pair
    for name, (previous, new) in extras.items():
        compile(new, name, 'exec', dont_inherit=True)
        if previous is not None:
            raise ValueError('No independent effects witness for this dependency')
    if base == edited:
        return set()
    compile(edited, 'qwen2_moe.py', 'exec', dont_inherit=True)
    # This witness observes the two native calls bordering the dispatch
    # interface. The rest of the module is executed in the full collector.
    start = base.index('    def _forward_router_experts(')
    middle = base[base.index('    def _gate_shared_output_out_of_place(', start):
                  base.index('    def forward(\n', start)]
    tail = base[base.index('class Qwen2MoeAttention(', start):]
    if not (edited.startswith(base[:start]) and edited.endswith(tail)):
        raise ValueError('Unobserved framework dependency')
    body = edited[start:-len(tail)]
    if body.count(middle) != 1:
        raise ValueError('Unobserved alternate stream effects')
    code = compile_scope('if True:\n'+body.replace(middle, ''), 'dispatch', safe_name)
    helper_code = {name:compile_scope(new, name, safe_name) for name, (_, new) in extras.items()}
    consumed = set()
    bf16 = object()
    class Value:
        __slots__ = ()
        shape, dtype = (8, 4096), bf16
        def view(self, *shape):
            if shape not in ((-1,4096), self.shape):
                raise ValueError('Unobserved activation view')
            return self
        def is_contiguous(self):
            return True

    def no(*args):
        return False

    backend = Frozen(is_deepep=no, is_deepep_v2=no, is_mori=no, is_ascend_fuseep=no)
    for rank in range(8):
        modules = {}
        def imports(name, globals=None, locals=None, fromlist=(), level=0):
            if level or not fromlist or name not in helper_code:
                raise ValueError('Unobserved helper import')
            if name not in modules:
                ns = dict(__builtins__=builtins)
                exec(helper_code[name], ns)
                modules[name] = Frozen(**ns)
                consumed.add(name)
            return modules[name]
        builtins = dict(__import__=imports, getattr=lambda obj,key,*a: getattr(obj,safe_name(key),*a),
                        len=len, range=range, enumerate=enumerate, tuple=tuple, zip=zip,
                        list=list, RuntimeError=RuntimeError)
        namespace = dict(__builtins__=builtins, _use_aiter=False, torch=Frozen(bfloat16=bf16),
                         os=Frozen(environ=Frozen(get=env.get)), is_npu=no, use_intel_amx_backend=no,
                         get_parallel=lambda: Frozen(moe_ep_rank=rank, moe_ep_size=8, tp_size=8),
                         get_moe_a2a_backend=lambda: backend)
        methods = {}
        exec(code, namespace, methods)
        if any(not callable(fn) or name.startswith('__') for name, fn in methods.items()):
            raise ValueError('Non-method dispatch state')
        block_type = type('Block', (Frozen,), methods)
        for layer in range(60):
            x, logits, ids, shared, partial, gate_weight = (Value() for _ in range(6))
            calls = []
            def op(name, dependencies, output):
                def apply(*values, **kw):
                    if kw not in ({}, dict(apply_gate=False)) or values != dependencies:
                        raise WrongResult('Changed native primitive inputs')
                    calls.append(name)
                    return output
                return apply
            namespace['fused_gate_sigmoid_mul_add'] = op('mix', (x, gate_weight, shared, partial), None)
            class Routed:
                quant_method = Frozen(w13_swiglu_interleaved=True)
                w13_weight = Frozen(shape=(64,2048,4096))
                w2_weight = Frozen(shape=(64,4096,1024))
                __call__ = staticmethod(op('experts', (x,ids), partial))
            block = block_type(layer_id=layer, _use_mega_moe=False, reduce_results=False, alt_stream=None,
                               enable_shared_expert_fusion=False, shared_expert=True,
                               shared_expert_gate=Frozen(weight=Frozen(squeeze=lambda: gate_weight)),
                               _forward_shared_experts=op('shared', (x,), shared),
                               gate=op('router', (x,), (logits, None)), topk=op('topk', (x, logits), ids),
                               experts=Routed())
            output = block.forward(x, Frozen(can_run_tbo=False, forward_mode=Frozen(is_decode=lambda: True)))
            if output is not partial or any(name not in calls for name in ('shared','router','topk','experts','mix')):
                raise WrongResult('Forward lost expert work or returned the wrong dependency')
            if len(calls) != 5 or calls[-1] != 'mix':
                raise ValueError('Unpriced additional work')
    return consumed
