"""Capture the first linear-attention layer at the BF16 row-parallel projection boundary."""
import ast
import os
from pathlib import Path

import torch

_step = 0
_fields = {}
_detail = os.environ.get("RBB_GDN_DETAIL") == "1"
_active = None


def observe(module, batch, stage, tensor):
    global _step, _active
    if _step >= 4 or module.layer_id != 0 or not batch.forward_mode.is_decode():
        return
    n = 128 // int(os.environ["RBB_ROUTER_DP_SIZE"])
    if (batch.seq_lens.numel() != n or len(batch.rids) != n or
            (n == 64 and list(batch.global_num_tokens_cpu or []) != [64, 64])):
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Layer diagnostics require eager decode")
    if isinstance(tensor, tuple):
        tensor = tensor[0]
    if not isinstance(tensor, torch.Tensor) or tensor.numel() % n:
        raise ValueError(f"Invalid diagnostic tensor at {stage}")
    if stage == "normalized" and _detail:
        _active = (module, batch)
    _fields[stage] = tensor.detach().reshape(n, -1).clone()
    if stage == "local_output":
        expected = {"normalized", "state_out", "gated", "local_output"}
        if _detail:
            expected.update(f"proj_{key}" for key in ("q", "k", "v", "z", "b", "a"))
            expected.update(f"rec_{key}" for key in ("q", "k", "v", "a", "b", "state_probe"))
        if _fields.keys() != expected:
            raise ValueError(f"Missing projection boundary at {_fields.keys()}")
        rank = torch.distributed.get_rank()
        dst = Path(os.environ["RBB_DIAGNOSTIC_DIR"]) / f"attention-step{_step}-rank{rank}.pt"
        record = dict(rids=list(batch.rids), input_ids=batch.input_ids.cpu(), positions=batch.positions.cpu(),
                      sequence_lengths=batch.seq_lens.cpu(), attn_tp_rank=module.attn_tp_rank,
                      attn_tp_size=module.attn_tp_size, fields={k: t.cpu() for k, t in _fields.items()})
        tmp = dst.with_suffix(".tmp")
        torch.save(record, tmp)
        tmp.replace(dst)
        _active = None
        _fields.clear()
        _step += 1


def projections(module, batch, qkvz, ba):
    if _active is None or _active[0] is not module:
        return
    values = module.fix_query_key_value_ordering(qkvz, ba)
    for name, value in zip(("q", "k", "v", "z", "b", "a"), values, strict=True):
        observe(module, batch, f"proj_{name}", value)


def recurrence(q, k, v, a, b, state, slots):
    if _active is None:
        return
    module, batch = _active
    for name, value in (("q", q), ("k", k), ("v", v), ("a", a), ("b", b)):
        observe(module, batch, f"rec_{name}", value)
    # Identical fixed coordinates per global value head, including all rows, bounded storage.
    probe = state[slots.long(), :, ::16, ::16]
    observe(module, batch, "rec_state_probe", probe)


def instrument_kernel(source):
    tree = ast.parse(source)
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashInferGDNKernel"]
    fn, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "decode"]
    first = fn.body[0]
    lines = source.splitlines(keepends=True)
    lines.insert(first.lineno - 1, "        capture_bs128_layer0.recurrence(q, k, v, a, b, ssm_states, cache_indices)\n")
    lines.insert(cls.lineno - 1, "import capture_bs128_layer0\n")
    updated = "".join(lines)
    compile(updated, "gdn_flashinfer.py", "exec")
    return updated


def instrument(source):
    tree = ast.parse(source)
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen3_5GatedDeltaNet"]
    forward, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"]
    marks = [
        ("projected_states_qkvz, projected_states_ba = self._forward_input_proj(hidden_states)", "normalized", "hidden_states"),
        ("z_shape_og = z.shape", "state_out", "core_attn_out"),
        ("output, _ = self.out_proj(core_attn_out)", "gated", "core_attn_out"),
        ("return output", "local_output", "output"),
    ]
    edits = [(cls.lineno - 1, "import capture_bs128_layer0\n")]
    for expression, stage, tensor in marks:
        node, = [n for n in forward.body if ast.unparse(n) == expression]
        edits.append((node.lineno - 1, f'        capture_bs128_layer0.observe(self, forward_batch, "{stage}", {tensor})\n'))
    projection, = [n for n in forward.body if ast.unparse(n) == marks[0][0]]
    edits.append((projection.end_lineno, "        capture_bs128_layer0.projections(self, forward_batch, projected_states_qkvz, projected_states_ba)\n"))
    lines = source.splitlines(keepends=True)
    for offset, addition in sorted(edits, reverse=True):
        lines.insert(offset, addition)
    updated = "".join(lines)
    compile(updated, "qwen3_5.py", "exec")
    return updated
