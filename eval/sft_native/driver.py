"""Run the pinned judge main, adding a read-only observer to each job's PYTHONPATH."""
import inspect
from pathlib import Path
import sys

sys.path.insert(0, '/observer')
import bench_moe_sft_122b_16gpu as judge

launch = judge.run_16gpu_sft


def observe(*args, **kwargs):
    call = inspect.signature(launch).bind(*args, **kwargs)
    phase = Path(call.arguments['out_dir']).name
    if phase not in ('ref', 'cand_transfer'):
        raise ValueError('Unexpected native phase')
    env = dict(call.arguments.get('cand_env') or ())
    env.update(SLIME_WITNESS_PHASE=phase,
               PYTHONPATH='/observer:%s:%s' % (call.arguments['megatron_dir'], call.arguments['slime_dir']))
    call.arguments['cand_env'] = env
    return launch(*call.args, **call.kwargs)


judge.run_16gpu_sft = observe
judge.main()
