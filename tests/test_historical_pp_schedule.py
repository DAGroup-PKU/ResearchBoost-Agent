"""Run the archived Megatron schedule with instrumented layer/P2P boundaries.

This checks which microbatches are live per stage. Bytes and times require
independent measurements of the layer and communication callbacks.
"""
import __future__
import ast
import contextlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys
import tarfile


class Groups:
    tp = None
    cp = SimpleNamespace(size=lambda: 8)


class Channels:
    def __init__(self, stage, stages, config):
        self.current_stage = stage
        self.total_stages = stages
        self.is_pp_first_stage = stage == 0
        self.is_pp_last_stage = stage + 1 == stages
        self.config = config
        self.calls = Counter()

    def __getattr__(self, name):
        if name not in {"recv_forward", "recv_backward", "send_forward",
                        "send_backward", "send_forward_recv_backward",
                        "send_backward_recv_forward"}:
            raise AttributeError(name)
        def record(*args):
            self.calls[name] += 1
        return record


def run(schedule_source, stage):
    active = set()
    peaks = []
    config = SimpleNamespace(overlap_p2p_comm=False, finalize_model_grads_func=None,
                             grad_sync_func=None, no_sync_func=None, timers=None,
                             deallocate_pipeline_outputs=False,
                             num_microbatches_with_partial_activation_checkpoints=None)
    def forward(*args, current_microbatch, **kwargs):
        assert current_microbatch not in active
        active.add(current_microbatch)
        peaks.append(len(active))
        return current_microbatch, 0

    def backward(input_tensor, output_tensor, output_tensor_grad, config):
        active.remove(output_tensor)

    name = "forward_backward_pipelining_without_interleaving"
    ns = dict(contextlib=contextlib, get_model_config=lambda _: config,
              MultiModuleProcessGroupCollection=type("MultiGroup", (), {}),
              MultiModulePipelineCommunicator=type("MultiChannel", (), {}),
              ProcessGroupCollection=Groups, forward_step=forward, backward_step=backward,
              deallocate_output_tensor=lambda *_: None, check_first_val_step=lambda *_: False,
              get_tensor_shapes=lambda **_: [(1,)], torch=SimpleNamespace(
                  int=int, zeros=lambda *_, **kw: 0))
    exec(compile(schedule_source, "schedules.py", "exec",
                 flags=__future__.annotations.compiler_flag), ns)
    comm = Channels(stage, 2, config)
    ns[name](forward_step_func=None, data_iterator=None, model=object(),
             num_microbatches=8, seq_length=131072, micro_batch_size=1,
             p2p_communicator=comm, pg_collection=Groups())
    assert not active and len(peaks) == 8
    return max(peaks), comm.calls


if __name__ == "__main__":
    filename = "moe_sft/Megatron-LM/megatron/core/pipeline_parallel/schedules.py"
    submission = Path(sys.argv[1])
    if submission.is_dir():
        tree = ast.parse((submission / filename).read_bytes())
    else:
        with tarfile.open(submission) as archive:
            tree = ast.parse(archive.extractfile(filename).read())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and
              node.name == "forward_backward_pipelining_without_interleaving")
    result = [run(ast.Module([fn], type_ignores=[]), stage) for stage in (0, 1)]
    assert [r[0] for r in result] == [2, 1], result
    print("Archived PP2 schedule: peak live microbatches by stage = 2, 1")
