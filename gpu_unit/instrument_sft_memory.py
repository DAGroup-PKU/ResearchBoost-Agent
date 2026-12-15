"""Record native allocator counters around Slime's schedule and optimizer in a diagnostic run."""
import argparse
import ast
import inspect
from pathlib import Path


def measure(phase, rollout, step, invoke):
    import json
    from pathlib import Path

    import torch
    cuda = torch.cuda
    rank = torch.distributed.get_rank()
    device = cuda.current_device()
    directory = Path("/work/allocator")
    directory.mkdir(exist_ok=True)
    path = directory / f"rank{rank}-rollout{rollout}-step{step}-{phase}.json"
    def snapshot():
        free, total = cuda.mem_get_info(device)
        return dict(allocated=cuda.memory_allocated(device), reserved=cuda.memory_reserved(device),
                    free=free, total=total)
    record = dict(rank=rank, rollout=rollout, step=step, phase=phase, before=snapshot())
    cuda.reset_peak_memory_stats(device)
    try:
        value = invoke()
    except Exception as exc:
        record["status"] = type(exc).__name__
        raise
    else:
        record["status"] = "ok"
        return value
    finally:
        record.update(after=snapshot(), peak_allocated=cuda.max_memory_allocated(device),
                      peak_reserved=cuda.max_memory_reserved(device))
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record))
        temp.replace(path)


def instrument(source):
    module = ast.parse(source)
    train, = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == "train_one_step"]
    calls = {"forward_backward_func": "schedule", "optimizer.step": "optimizer"}
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line.encode()))
    raw = source.encode()
    edits = []
    for expression, phase in calls.items():
        call, = [n for n in ast.walk(train) if isinstance(n, ast.Call) and ast.unparse(n.func) == expression]
        start = offsets[call.lineno-1] + call.col_offset
        end = offsets[call.end_lineno-1] + call.end_col_offset
        wrapper = f'_measure_sft_memory("{phase}", rollout_id, step_id, lambda: '.encode()
        edits.append((start, end, wrapper + raw[start:end] + b")"))
    start = offsets[min([train.lineno, *[d.lineno for d in train.decorator_list]]) - 1]
    probe = inspect.getsource(measure).replace("def measure(", "def _measure_sft_memory(", 1)
    edits.append((start, start, probe.encode() + b"\n\n"))
    for start, end, content in sorted(edits, reverse=True):
        raw = raw[:start] + content + raw[end:]
    result = raw.decode()
    compile(result, "model.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(instrument(args.source.read_text()))
