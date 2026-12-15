"""Instrument the archived unfused router during a dedicated native diagnostic run."""
import ast
from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path
import sys

import torch

_decode = ContextVar("capture_seed_router_decode", default=None)
_rows = int(os.environ.get("RBB_ROUTER_ROWS", "8"))
_rank_zero_only = os.environ.get("RBB_ROUTER_RANK_ZERO_ONLY") == "1"
_capture_ranks = {int(r) for r in os.environ.get("RBB_ROUTER_RANKS", "").split(",") if r}
if not _capture_ranks and _rank_zero_only:
    _capture_ranks.add(0)
_dp_size = int(os.environ.get("RBB_ROUTER_DP_SIZE", "1"))
_steps = 0
_hidden = {}
_scores = []
_ids = []
_weights = []


def decode_scope(forward):
    @wraps(forward)
    def wrapped(self, hidden_states, *args, **kwargs):
        if _steps >= 4 or (_capture_ranks and torch.distributed.get_rank() not in _capture_ranks):
            return forward(self, hidden_states, *args, **kwargs)
        batch = kwargs.get("forward_batch", args[0] if args else None)
        eligible = batch is not None and batch.forward_mode.is_decode() and len(hidden_states) == _rows
        if eligible and _dp_size > 1:
            expected = _rows // _dp_size
            eligible = (batch.seq_lens.numel() == expected and batch.global_num_tokens_cpu is not None
                        and list(batch.global_num_tokens_cpu) == [expected] * _dp_size)
        token = _decode.set(batch if eligible else None)
        try:
            return forward(self, hidden_states, *args, **kwargs)
        finally:
            _decode.reset(token)
    return wrapped


def observe(block, scores, output, hidden=None):
    global _steps
    batch = _decode.get()
    if batch is None or _steps >= 4:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Router diagnostics require eager decode")
    selected = output.topk_ids
    if scores.shape != (_rows, 512) or selected.shape != (_rows, 10) or block.layer_id != len(_ids):
        raise ValueError("Unexpected original router geometry or layer order")
    aligned = os.environ.get("RBB_ROUTER_ROW_IDENTITY") == "1"
    if aligned and block.layer_id in (0, 1, 15, 30, 59):
        _hidden[block.layer_id] = hidden.detach().clone()
    _scores.append(scores.detach().clone())
    _ids.append(selected.detach().clone())
    _weights.append(output.topk_weights.detach().clone())
    if len(_ids) == 60:
        rank = torch.distributed.get_rank()
        path = Path(os.environ["RBB_DIAGNOSTIC_DIR"]) / f"router-step{_steps}-rank{rank}.pt"
        temporary = path.with_suffix(".tmp")
        metadata = {}
        if aligned:
            n = batch.seq_lens.numel()
            if (len(batch.rids) != n or len(set(batch.rids)) != n or
                    batch.input_ids.shape != (n,) or batch.positions.shape != (n,)):
                raise ValueError("Missing local request, token or position metadata")
            metadata = dict(rids=list(batch.rids), input_ids=batch.input_ids.cpu(),
                            positions=batch.positions.cpu(),
                            layer_hidden={k: t.cpu() for k, t in _hidden.items()})
            _hidden.clear()
        torch.save(dict(**metadata, scores=torch.stack(_scores).cpu(), selected=torch.stack(_ids).long().cpu(),
                        weights=torch.stack(_weights).cpu(), sequence_lengths=batch.seq_lens.detach().cpu()), temporary)
        temporary.replace(path)
        _weights.clear()
        _scores.clear()
        _ids.clear()
        _steps += 1


def instrument(source):
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Qwen2MoeSparseMoeBlock")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    router = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_router_experts")
    call, = [n for n in router.body if isinstance(n, ast.Assign) and ast.unparse(n.value) == "self.topk(hidden_states, router_logits)"]
    lines = source.splitlines(keepends=True)
    for index, addition in sorted([
        (forward.lineno - 1, "    @capture_seed_router.decode_scope\n"),
        (call.end_lineno, "        capture_seed_router.observe(self, router_logits, topk_output, hidden_states)\n"),
        (cls.lineno - 1, "import capture_seed_router\n"),
    ], reverse=True):
        lines.insert(index, addition)
    result = "".join(lines)
    compile(result, "qwen2_moe.py", "exec")
    return result


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(instrument(Path(sys.argv[1]).read_text()))
