"""Diagnostic CUDA events around the original forward graph, outside graph capture."""
import json
import os
from pathlib import Path
import sys

import torch


_pending = []
_finished = False


def replay(graph, batch):
    global _finished
    if _finished or not batch.forward_mode.is_decode() or batch.batch_size != 8:
        graph.replay()
        return
    directory = Path(os.environ["RBB_FORWARD_TIMINGS"])
    if not _pending and not (directory / "armed").exists():
        graph.replay()
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    _pending.append((start, end))
    if len(_pending) == 40:
        end.synchronize()
        values = [a.elapsed_time(b) for a, b in _pending]
        rank = torch.distributed.get_rank()
        (directory / f"rank{rank}.json").write_text(json.dumps(values))
        _finished = True
        _pending.clear()


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    original = source.read_text()
    needle = "            self._graphs[shape_key].replay()"
    if original.count(needle) != 1:
        raise ValueError("Could not identify a unique native graph launch")
    patched = original.replace(needle, "            from native_graph_timer import replay\n"
                               "            replay(self._graphs[shape_key], static_forward_batch)")
    compile(patched, str(output), "exec")
    output.write_text(patched)
