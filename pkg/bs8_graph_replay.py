"""Run the native deferred-prep and attention metadata selection on supplied runner state."""
import ast
from functools import lru_cache


@lru_cache(maxsize=4)
def metadata_selector(source):
    cls, = [n for n in ast.parse(source.read_bytes()).body if isinstance(n, ast.ClassDef) and n.name == "DecodeCudaGraphRunner"]
    load, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_batch"]
    outer, = [n for n in load.body if isinstance(n, ast.If) and "_deferred_decode_prep" in ast.unparse(n.test)]
    prep, = [n for n in outer.body if isinstance(n, ast.If) and "captured_req_width" in ast.unparse(n.test)]
    start, = [i for i, n in enumerate(prep.body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_can_fuse_meta"]
    select, = [i for i, n in enumerate(prep.body) if isinstance(n, ast.If) and ast.unparse(n.test) == "_can_fuse_meta"]
    # Skip the launch-only nonpadding-token argument computation and imports.
    # Keep the outer deferred state, tensor checks, actual backend lookup, and
    # every metadata eligibility condition in their original nesting order.
    prep.body = prep.body[start:select]
    prep.orelse = []
    outer.body = outer.body[:outer.body.index(prep)] + [prep]
    outer.orelse = []
    return compile(ast.Module([outer], type_ignores=[]), str(source), "exec")


def can_fuse_metadata(source, scope):
    runtime = dict(scope, _can_fuse_meta=False)
    exec(metadata_selector(source), runtime)
    return runtime["_can_fuse_meta"]
