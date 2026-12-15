"""Ray training-process observer. Missing hooks mean missing evidence, never a pass."""
from hashlib import sha256
import importlib.machinery
import json
import os
from pathlib import Path
import sys

from sft_inputs import BATCH, CAPTURE_STEP, SHAPE, STEPS, TOTAL, RESPONSE, file_digest, require

PHASE = os.environ.get('SLIME_WITNESS_PHASE')
TARGET = 'slime.backends.megatron_utils.model'
OUT = Path('/witness')


def observe_routes(model, mb, rank):
    # Calibration only. A recomputation has no Slime forward_step on its stack.
    for layer in model.modules():
        dispatcher = getattr(layer, 'token_dispatcher', None)
        manager = getattr(dispatcher, '_comm_manager', None)
        if manager is None:
            continue
        number = layer.layer_number
        original = getattr(manager, '_witness_original', manager.setup_metadata)
        manager._witness_original = original

        def setup(*args, original=original, manager=manager, number=number, **kwargs):
            result = original(*args, **kwargs)
            if find_frame('forward_step') is not None:
                manager.setup_metadata = original  # do not capture recomputes or subsequent steps
                ids = manager.token_indices
                require(tuple(ids.shape) == (16384, 8) and ids.min().item() >= 0 and ids.max().item() < 256,
                        'Invalid top-k route')
                with (OUT / 'routes' / f'{number}-{mb}-{rank%8}.bin').open('xb') as f:
                    f.write(ids.detach().cpu().numpy().astype('uint8').tobytes())
            return result
        manager.setup_metadata = setup


def find_frame(name):
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_globals.get('__name__') == TARGET and frame.f_code.co_name == name:
            return frame
        frame = frame.f_back
    return None


def install(module):
    import torch
    from megatron.core import parallel_state as ps
    original = module.get_batch
    counter = 0
    spec = json.loads(Path('/observer/job.json').read_text())

    def get_batch(*args, **kwargs):
        nonlocal counter
        batch = original(*args, **kwargs)
        frame = find_frame('forward_step')
        if not frame:
            return batch
        train = frame
        while train and not (train.f_globals.get('__name__') == TARGET and 'rollout_id' in train.f_locals):
            train = train.f_back
        require(train is not None, 'Cannot identify training step')
        rank = torch.distributed.get_rank()
        vpp = ps.get_virtual_pipeline_model_parallel_world_size() or 1
        model_obj = frame.f_locals.get('model')
        while hasattr(model_obj, 'module'):
            model_obj = model_obj.module
        vp_stage = getattr(model_obj, 'vp_stage', None)
        is_primary_vp = (vpp == 1) or (vp_stage in (None, 0))
        step, mb = divmod(counter, BATCH)
        if is_primary_vp:
            require(step == train.f_locals['rollout_id'] and step < STEPS, 'Unexpected step order')
        pp, cp = divmod(rank, 8)
        if is_primary_vp and not counter:
            settings = module.get_args()
            shape = {k: getattr(settings, k) for k in SHAPE}
            mesh = [torch.distributed.get_world_size(), ps.get_tensor_model_parallel_world_size(),
                    ps.get_pipeline_model_parallel_world_size(), ps.get_context_parallel_world_size(),
                    ps.get_expert_model_parallel_world_size(), ps.get_expert_tensor_parallel_world_size(),
                    ps.get_pipeline_model_parallel_rank(), ps.get_context_parallel_rank(),
                    ps.get_expert_model_parallel_rank()]
            files = dict()
            for name in spec['modules']:
                path = Path(sys.modules[name].__file__).resolve(strict=True)
                files[name] = [str(path), file_digest(path)]
            flags = dict((k, os.environ.get(k)) for k in spec['environment'])
            record = dict(job=spec['nonce'], node=int(os.environ['WITNESS_NODE']), phase=PHASE, rank=rank,
                          mesh=mesh, shape=shape, files=files, environment=flags,
                          device=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))
            with (OUT / f'{PHASE}-{rank}.json').open('x') as f:
                json.dump(record, f)
        ids, = batch['unconcat_tokens']
        mask, = batch['loss_masks']
        require(ids.shape == (TOTAL,) and mask.shape == (RESPONSE,) and
                list(batch['total_lengths']) == [TOTAL] and list(batch['response_lengths']) == [RESPONSE],
                'Unexpected training sequence length')
        full = ids.detach().cpu().numpy()
        suffix = mask.detach().cpu().numpy()
        require(full.min() >= 0 and full.max() < 2**31 and (suffix == 1).all(), 'Unexpected response or token')
        # Check the actual packed zig-zag shard, not just the unsliced prompt.
        import numpy as np
        def local(values):
            chunks = values.reshape(16, -1)
            return np.concatenate([chunks[cp], chunks[15-cp]])[None, :]
        aligned = np.pad(suffix, (TOTAL-RESPONSE-1, 1))
        require(np.array_equal(local(full), batch['tokens'].detach().cpu().numpy()) and
                np.array_equal(local(aligned), batch['full_loss_masks'].detach().cpu().numpy()), 'Wrong CP shard')
        if is_primary_vp:
            row = sha256(full.astype('<u4').tobytes() + suffix.astype('uint8').tobytes()).hexdigest()
            with (OUT / f'{PHASE}-{rank}.rows').open('a') as f:
                f.write(f'{step}:{mb}:{row}\n')
            if PHASE == 'cand_transfer' and spec['capture'] and step == CAPTURE_STEP:
                observe_routes(frame.f_locals['model'], mb, rank)
            counter += 1
        return batch
    module.get_batch = get_batch


class Observer:
    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname == TARGET:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            native = spec.loader.exec_module
            def execute(module):
                native(module)
                install(module)
            spec.loader.exec_module = execute
            return spec


if PHASE in ('ref', 'cand_transfer'):
    sys.meta_path.insert(0, Observer)
