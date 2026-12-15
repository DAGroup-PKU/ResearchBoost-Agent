"""Prepare a diagnostic-only copy of an archived SGLang model file for eager route collection."""
import ast
from pathlib import Path
import sys


def instrument(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Qwen2MoeSparseMoeBlock")
    forward=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    launches=[n for n in ast.walk(forward) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
              and isinstance(n.value.func,ast.Name) and n.value.func.id in {
                  "hopper_bf16_full_moe_coop","hopper_bf16_full_moe_rep4",
                  "hopper_bf16_full_moe_ep4_h3072","hopper_bf16_full_moe_ep8"}]
    if not launches:
        raise ValueError("Source has no supported fused launches")
    lines=source.splitlines(keepends=True)
    for n in sorted(launches,key=lambda v:v.end_lineno,reverse=True):
        indent=" "*n.col_offset
        lines[n.end_lineno:n.end_lineno]=[
            indent+"from native_route_recorder import record_layer\n",
            indent+f'record_layer(self,hidden_states,forward_batch,"{n.value.func.id}",get_parallel().moe_ep_rank)\n']
    out="".join(lines)
    compile(out,"instrumented qwen2_moe.py","exec")
    return out


if __name__=="__main__":
    Path(sys.argv[2]).write_text(instrument(Path(sys.argv[1]).read_text()))
