"""Record allocator and driver counters during native BS8 expert loading."""
import argparse
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path

_layer = ContextVar("bs8_load_call", default=None)
_next = 0


def snapshot():
    import torch
    cuda = torch.cuda
    free, total = cuda.mem_get_info()
    stats = cuda.memory_stats()
    return dict(free=free, total=total, allocated=stats["allocated_bytes.all.current"],
                active=stats["active_bytes.all.current"], reserved=stats["reserved_bytes.all.current"],
                inactive_split=stats["inactive_split_bytes.all.current"])


def record(phase, before, after):
    import torch
    call = _layer.get()
    path = Path(os.environ["RBB_DIAGNOSTIC_DIR"]) / f"load-rank{torch.distributed.get_rank()}.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps(dict(layer=call, phase=phase, before=before, after=after)) + "\n")


@contextmanager
def transfer(peer_distance):
    # The first exchange with each peer can create persistent communicator allocations.
    if _layer.get() != 0:
        yield
        return
    before = snapshot()
    try:
        yield
    finally:
        record(f"peer_{peer_distance}", before, snapshot())


def observe(function):
    @wraps(function)
    def wrapped(self, layer):
        global _next
        if tuple(layer.w13_weight.shape) != (64, 2048, 4096):
            return function(self, layer)
        token = _layer.set(_next)
        _next += 1
        before = snapshot()
        try:
            return function(self, layer)
        finally:
            try:
                record("expert_load", before, snapshot())
            finally:
                _layer.reset(token)
    return wrapped


def instrument(source):
    tree = ast.parse(source)
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnquantizedFusedMoEMethod"]
    fn, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "process_weights_after_loading"]
    if fn.decorator_list:
        raise ValueError("Unexpected native loader decorator")
    lines = source.splitlines(keepends=True)
    # Wrap the original request and its waits, without introducing an extra synchronize.
    blocks = [n for n in ast.walk(fn) if isinstance(n, ast.For) and
              ast.unparse(n.iter) == "dist.batch_isend_irecv(ops)" and
              any(isinstance(a, ast.Name) and a.id == "req" for a in ast.walk(n.target))]
    for block in sorted(blocks, key=lambda n: n.lineno, reverse=True):
        # EP8's spread exchange uses d; other kernel families have different peer mappings.
        if not any(isinstance(parent, ast.For) and ast.unparse(parent.target) == "d"
                   and ast.unparse(parent.iter) == "range(1, 8)" and block in ast.walk(parent)
                   for parent in ast.walk(fn)):
            continue
        start, stop = block.lineno - 1, block.end_lineno
        indent = " " * block.col_offset
        lines[start:stop] = [indent + "with _bs8_load.transfer(d):\n", *["    " + line for line in lines[start:stop]]]
    lines.insert(fn.lineno - 1, "    @_bs8_load.observe\n")
    first = min([cls.lineno, *[d.lineno for d in cls.decorator_list]])
    lines.insert(first - 1, "import capture_bs8_loading as _bs8_load\n\n")
    result = "".join(lines)
    compile(result, "unquant.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(instrument(args.source.read_text()))
