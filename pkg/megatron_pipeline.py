"""Run the archived non-interleaved Megatron schedule with differentiable CPU stage modules."""
import __future__
import ast
import contextlib
from math import prod
from pathlib import Path
import sys
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from routing_workload import pipeline_microbatch


class SavedStorage:
    """Live storage retained by autograd, excluding resident model parameter storage."""
    def __init__(self, model):
        chunks = model if isinstance(model, (list, tuple)) else [model]
        self.parameters = {p.untyped_storage()._cdata for chunk in chunks for p in chunk.parameters()}
        self.refs = {}
        self.peak_bytes = 0

    @property
    def live_bytes(self):
        # CheckpointWithoutOutput can resize a saved storage to zero and restore it.
        return sum(storage.nbytes() for _, storage in self.refs.values())

    def pack(self, tensor):
        storage = tensor.untyped_storage()
        key = storage._cdata
        if not storage.nbytes() or key in self.parameters:
            return tensor.detach()
        if key not in self.refs:
            self.refs[key] = [0, storage]
        self.refs[key][0] += 1
        self.peak_bytes = max(self.peak_bytes, self.live_bytes)
        return SavedTensor(self, tensor.detach(), key)

    @staticmethod
    def unpack(packed):
        return packed.tensor if isinstance(packed, SavedTensor) else packed


class SavedTensor:
    def __init__(self, tracker, tensor, key):
        self.tracker, self.tensor, self.key = tracker, tensor, key

    def __del__(self):
        tracker = self.tracker
        tracker.refs[self.key][0] -= 1
        if tracker.refs[self.key][0] == 0:
            del tracker.refs[self.key]


def incomplete_work():
    if directory := os.getenv('TRANSFER_LAW_TRAINING_TRACE_DIR'):
        (Path(directory) / f'incomplete-{dist.get_rank()}.json').write_text('true')
    raise ValueError('Missing required pipeline work')


class _SendHandle:
    def __init__(self, request, wire):
        self._request = request
        self._wire = wire
        self._done = False

    def wait(self):
        if not self._done:
            self._request.wait()
            self._done = True


class _RecvHandle:
    def __init__(self, request, value, wire, on_done):
        self._request = request
        self._value = value
        self._wire = wire
        self._on_done = on_done
        self._done = False

    def wait(self):
        if not self._done:
            self._request.wait()
            self._on_done(self._value, self._wire)
            self._done = True


class Channels:
    def __init__(self, shape, dtype, config, device, group, phase_costs=None):
        self.group = group
        self.pp_group = group
        self.current_stage = dist.get_rank(group)
        self.total_stages = dist.get_world_size(group)
        self.is_pp_first_stage = self.current_stage == 0
        self.is_pp_last_stage = self.current_stage == self.total_stages - 1
        self.virtual_pipeline_model_parallel_size = getattr(config, "virtual_pipeline_model_parallel_size", None)
        self.config = config
        self.shape, self.dtype, self.device = shape, dtype, torch.device(device)
        self.sent_bytes = 0
        self.phase_costs = phase_costs
        self._vpp_send_seq = {10: 0, 20: 0}
        self._vpp_recv_seq = {10: 0, 20: 0}

    def _ring_peer(self, delta):
        return (self.current_stage + delta) % self.total_stages

    def _vpp_post_send(self, value, delta, tag):
        if value is None:
            incomplete_work()
        data = value.detach().contiguous()
        if tuple(data.shape) != self.shape or data.dtype != self.dtype or data.device != self.device:
            raise ValueError("PP send disagrees with declared boundary")
        self.sent_bytes += data.nbytes
        peer_rank = self._ring_peer(delta)
        seq = self._vpp_send_seq[tag]
        self._vpp_send_seq[tag] += 1
        msg_id = (0 if tag == 10 else 1) * 100000 + seq
        batch = getattr(value, "_sft_mb", 0)
        chunk = getattr(value, "_sft_chunk", 0)
        if self.phase_costs is not None:
            nbytes = prod(self.shape) * self.dtype.itemsize
            members = tuple(dist.get_process_group_ranks(self.group))
            event = dict(
                pp_send=msg_id,
                peer=dist.get_global_rank(self.group, peer_rank),
                send_bytes=nbytes,
                recv_bytes=0,
                shape=self.shape,
                members=members,
                dtype=str(self.dtype).removeprefix("torch."),
                send_mb=int(batch),
                send_chunk=int(chunk),
                is_backward=(tag == 20),
            )
            self.phase_costs.activity.append(event)
        wire = torch.tensor((*self.shape, int(batch), int(chunk), int(msg_id)), dtype=torch.int64) if self.device.type == "meta" else data
        req = dist.isend(wire, group=self.group, group_dst=peer_rank, tag=tag)
        return _SendHandle(req, wire)

    def _vpp_post_recv(self, delta, tag, requires_grad):
        peer_rank = self._ring_peer(delta)
        value = torch.empty(self.shape, dtype=self.dtype, device=self.device).requires_grad_(requires_grad)
        wire = torch.empty(len(self.shape) + 3, dtype=torch.int64) if self.device.type == "meta" else value
        seq = self._vpp_recv_seq[tag]
        self._vpp_recv_seq[tag] += 1
        req = dist.irecv(wire, group=self.group, group_src=peer_rank, tag=tag)

        def on_done(val, buf):
            if self.device.type == "meta":
                *shape, batch, chunk, msg_id = buf.tolist()
                if tuple(shape) != self.shape:
                    raise ValueError("PP receive geometry mismatch")
                val._sft_mb = int(batch)
                val._sft_chunk = int(chunk)
            else:
                batch, chunk = 0, 0
                msg_id = (0 if tag == 10 else 1) * 100000 + seq
            if self.phase_costs is not None:
                nbytes = prod(self.shape) * self.dtype.itemsize
                members = tuple(dist.get_process_group_ranks(self.group))
                event = dict(
                    pp_recv_wait=int(msg_id),
                    peer=dist.get_global_rank(self.group, peer_rank),
                    send_bytes=0,
                    recv_bytes=nbytes,
                    shape=self.shape,
                    members=members,
                    dtype=str(self.dtype).removeprefix("torch."),
                    recv_mb=int(batch),
                    recv_chunk=int(chunk),
                    is_backward=(tag == 20),
                )
                self.phase_costs.activity.append(event)

        return value, _RecvHandle(req, value, wire, on_done)

    def send_forward_recv_forward(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False):
        handles = {}
        if output_tensor is not None:
            handles["send_next"] = self._vpp_post_send(output_tensor, 1, 10)
        input_tensor = None
        if recv_prev:
            input_tensor, handles["recv_prev"] = self._vpp_post_recv(-1, 10, True)
        if overlap_p2p_comm:
            return input_tensor, (handles or None)
        for h in handles.values():
            h.wait()
        return input_tensor

    def send_backward_recv_backward(self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm=False):
        handles = {}
        if input_tensor_grad is not None:
            handles["send_prev"] = self._vpp_post_send(input_tensor_grad, -1, 20)
        output_tensor_grad = None
        if recv_next:
            output_tensor_grad, handles["recv_next"] = self._vpp_post_recv(1, 20, False)
        if overlap_p2p_comm:
            return output_tensor_grad, (handles or None)
        for h in handles.values():
            h.wait()
        return output_tensor_grad

    def send_forward_backward_recv_forward_backward(self, output_tensor, input_tensor_grad, recv_prev, recv_next, tensor_shape):
        handles = []
        if output_tensor is not None:
            handles.append(self._vpp_post_send(output_tensor, 1, 10))
        if input_tensor_grad is not None:
            handles.append(self._vpp_post_send(input_tensor_grad, -1, 20))
        input_tensor = None
        if recv_prev:
            input_tensor, h = self._vpp_post_recv(-1, 10, True)
            handles.append(h)
        output_tensor_grad = None
        if recv_next:
            output_tensor_grad, h = self._vpp_post_recv(1, 20, False)
            handles.append(h)
        for h in handles:
            h.wait()
        return input_tensor, output_tensor_grad

    def record_exchange(self, offset, send=False, recv=False):
        if self.phase_costs is not None:
            nbytes = prod(self.shape) * self.dtype.itemsize
            exchange = dict(peer=self.current_stage + offset, send_bytes=nbytes if send else 0,
                            recv_bytes=nbytes if recv else 0, shape=self.shape,
                            members=tuple(dist.get_process_group_ranks(self.group)),
                            dtype=str(self.dtype).removeprefix("torch."))
            self.phase_costs.execution.append(exchange)
            self.phase_costs.activity.append(dict(exchange, peer=dist.get_global_rank(self.group, exchange["peer"])))

    def send(self, value, offset):
        if value is None:
            incomplete_work()
        data = value.detach().contiguous()
        if tuple(data.shape) != self.shape or data.dtype != self.dtype or data.device != self.device:
            raise ValueError("PP send disagrees with declared boundary")
        self.sent_bytes += data.nbytes
        if self.device.type == "meta":
            batch = value._sft_mb
            if self.phase_costs is not None:
                self.phase_costs.activity[-1]["send_mb"] = batch
            data = torch.tensor((*self.shape, batch), dtype=torch.int64)
        request = dist.isend(data, group=self.group, group_dst=self.current_stage + offset, tag=int(offset > 0))
        return request, data

    def recv(self, offset):
        value = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        wire = torch.empty(len(self.shape)+1, dtype=torch.int64) if self.device.type == "meta" else value
        dist.recv(wire, group=self.group, group_src=self.current_stage + offset, tag=int(offset < 0))
        if self.device.type == "meta":
            *shape, batch = wire.tolist()
            if tuple(shape) != self.shape:
                raise ValueError("PP receive geometry mismatch")
            value._sft_mb = batch
            if self.phase_costs is not None:
                self.phase_costs.activity[-1]["recv_mb"] = batch
        return value.requires_grad_(offset < 0)

    def recv_forward(self, shapes, first):
        if not first:
            if self.virtual_pipeline_model_parallel_size is not None:
                return self.send_forward_recv_forward(None, True, shapes, overlap_p2p_comm=False)
            self.record_exchange(-1, recv=True)
            return self.recv(-1)

    def recv_backward(self, shapes, last):
        if not last:
            if self.virtual_pipeline_model_parallel_size is not None:
                return self.send_backward_recv_backward(None, True, shapes, overlap_p2p_comm=False)
            self.record_exchange(1, recv=True)
            return self.recv(1)

    def send_forward(self, value, last):
        if not last:
            self.record_exchange(1, send=True)
            self.send(value, 1)[0].wait()

    def send_backward(self, value, first):
        if not first:
            self.record_exchange(-1, send=True)
            self.send(value, -1)[0].wait()

    def send_forward_recv_backward(self, value, shapes, last):
        if not last:
            self.record_exchange(1, send=True, recv=True)
            request, data = self.send(value, 1)
            grad = self.recv(1)
            request.wait()
            return grad

    def send_backward_recv_forward(self, value, shapes, first):
        if not first:
            self.record_exchange(-1, send=True, recv=True)
            request, data = self.send(value, -1)
            activation = self.recv(-1)
            request.wait()
            return activation


def _reconstruct(steps, comm, config, model, forward, backward, release, count):
    """Execute validated dataflow with independent native autograd and DDP."""
    activations, outputs, gradients, outgoing = {}, {}, {}, {}
    first = comm.is_pp_first_stage
    remaining = count
    with contextlib.ExitStack() as accumulation:
        if config.no_sync_func:
            accumulation.enter_context(config.no_sync_func())
        for op, batch, rx in steps:
            if op == 'forward':
                x = None if first else activations[batch]
                y, _ = forward(None, None, model, count, x, [], config, current_microbatch=batch)
                outputs[batch] = y
                if not first:
                    release(y, config.deallocate_pipeline_outputs)
                del x, y
            elif op == 'backward':
                remaining -= 1
                if remaining == 0:
                    accumulation.close()
                dx = backward(activations.pop(batch, None), outputs.pop(batch), gradients.pop(batch, None), config)
                if not first:
                    outgoing[batch] = dx
                del dx
            elif first:
                if batch is None:
                    gradients[rx] = comm.recv_backward(None, False)
                else:
                    if rx is None:
                        comm.send_forward(outputs[batch], False)
                    else:
                        gradients[rx] = comm.send_forward_recv_backward(outputs[batch], None, False)
                    release(outputs[batch], config.deallocate_pipeline_outputs)
            elif batch is None:
                activations[rx] = comm.recv_forward(None, False)
            elif rx is None:
                comm.send_backward(outgoing.pop(batch), False)
            else:
                activations[rx] = comm.send_backward_recv_forward(outgoing.pop(batch), None, False)
    if remaining or activations or outputs or gradients or outgoing:
        raise ValueError('Unconsumed PP buffers')


def _reconstruct_vpp(steps, comm, config, models, forward, backward, release, count):
    """Execute validated interleaved VPP dataflow with independent native autograd and DDP."""
    vpp = len(models)
    activations, outputs, gradients, outgoing = {}, {}, {}, {}
    pending_sends = []
    first_stage = comm.is_pp_first_stage
    last_stage = comm.is_pp_last_stage
    remaining = [count] * vpp
    no_sync_stacks = [contextlib.ExitStack() for _ in range(vpp)]
    try:
        for c, m in enumerate(models):
            ns = getattr(m, "no_sync", None)
            if ns is not None:
                no_sync_stacks[c].enter_context(ns())
        for step in steps:
            op = step[0]
            if op == 'forward':
                _, batch, chunk = step
                x = None if (first_stage and chunk == 0) else activations[(chunk, batch)]
                y, _ = forward(
                    None, None, models[chunk], count, x, [], config,
                    current_microbatch=batch, vp_stage=chunk,
                    is_last_stage=(last_stage and chunk == vpp - 1),
                )
                outputs[(chunk, batch)] = y
                if last_stage and chunk == vpp - 1:
                    release(y, config.deallocate_pipeline_outputs)
                del x, y
            elif op == 'backward':
                _, batch, chunk = step
                remaining[chunk] -= 1
                if remaining[chunk] == 0:
                    no_sync_stacks[chunk].close()
                dx = backward(
                    activations.pop((chunk, batch), None),
                    outputs.pop((chunk, batch)),
                    gradients.pop((chunk, batch), None),
                    config,
                )
                if not (first_stage and chunk == 0):
                    outgoing[(chunk, batch)] = dx
                del dx
            elif op == 'pp_send':
                _, batch, chunk, is_bwd = step
                if is_bwd:
                    tensor = outgoing.pop((chunk, batch))
                    pending_sends.append(comm._vpp_post_send(tensor, -1, 20))
                else:
                    tensor = outputs[(chunk, batch)]
                    pending_sends.append(comm._vpp_post_send(tensor, 1, 10))
                    release(tensor, config.deallocate_pipeline_outputs)
            elif op == 'pp_recv_wait':
                _, batch, chunk, is_bwd = step
                if is_bwd:
                    tensor, h = comm._vpp_post_recv(1, 20, False)
                    h.wait()
                    gradients[(chunk, batch)] = tensor
                else:
                    tensor, h = comm._vpp_post_recv(-1, 10, True)
                    h.wait()
                    activations[(chunk, batch)] = tensor
            else:
                raise ValueError(f'Unknown VPP reconstruct op: {op}')
        for h in pending_sends:
            h.wait()
    finally:
        for st in no_sync_stacks:
            st.close()
    if any(remaining) or activations or outputs or gradients or outgoing:
        raise ValueError('Unconsumed VPP buffers')


def run_stage(schedule_path, model, microbatches, tensor_shape, dtype, source, loss, cp_size=1, device="cpu", pp_group=None, phase_costs=None, program=None):
    """Use one Gloo rank per PP stage, with uniform activation boundary geometry.

    source(microbatch) provides input on stage zero. loss(output, microbatch) on
    the last stage supplies the caller's loss scaling across microbatches.
    """
    is_vpp = isinstance(model, (list, tuple))
    models = list(model) if is_vpp else [model]
    vpp_size = len(models) if is_vpp else None
    base_cfg = getattr(models[0], "config", None)
    if is_vpp:
        no_sync_list = [getattr(m, "no_sync", None) for m in models]
        no_sync_func = no_sync_list if all(no_sync_list) else None
    else:
        no_sync_func = getattr(model, "no_sync", None)
    config = SimpleNamespace(
        overlap_p2p_comm=bool(getattr(base_cfg, "overlap_p2p_comm", False)) if is_vpp else False,
        batch_p2p_comm=False,
        barrier_with_L1_time=False,
        overlap_p2p_comm_warmup_flush=False,
        overlap_moe_expert_parallel_comm=False,
        virtual_pipeline_model_parallel_size=vpp_size,
        microbatch_group_size_per_vp_stage=getattr(base_cfg, "microbatch_group_size_per_vp_stage", 2) if is_vpp else 1,
        cuda_graph_impl=None,
        param_sync_func=None,
        finalize_model_grads_func=None,
        enable_autocast=False,
        variable_seq_lengths=False,
        sequence_parallel=False,
        hidden_size=tensor_shape[-1],
        calculate_per_token_loss=True,
        grad_sync_func=None,
        no_sync_func=no_sync_func,
        timers=None,
        grad_scale_func=None,
        deallocate_pipeline_outputs=getattr(base_cfg, "deallocate_pipeline_outputs", False),
        num_microbatches_with_partial_activation_checkpoints=None,
    )
    comm = Channels(tensor_shape, dtype, config, device, pp_group if pp_group is not None else dist.group.WORLD, phase_costs)
    saved = SavedStorage(models)
    live = {}
    events = []
    native_forward = None
    def _is_first_chunk(module, vp_stage=None):
        inner = getattr(module, "module", module)
        if hasattr(inner, "first"):
            return bool(inner.first)
        if vpp_size is not None and vp_stage is not None:
            return comm.is_pp_first_stage and vp_stage == 0
        return comm.is_pp_first_stage

    def _is_last_chunk(module, vp_stage=None):
        inner = getattr(module, "module", module)
        if hasattr(inner, "last"):
            return bool(inner.last)
        if vpp_size is not None and vp_stage is not None:
            return comm.is_pp_last_stage and vp_stage == vpp_size - 1
        return comm.is_pp_last_stage

    def compute(iterator, module, *args):
        # Slime's input/loss edge is supplied by SFTPipelineStage. It already
        # applies the per-token loss; native forward_step must not divide again.
        from routing_workload import current_microbatch
        mb = current_microbatch()
        first_chunk = _is_first_chunk(module)
        x = source(mb) if first_chunk else inputs[0]
        if comm.device.type == 'meta' and not first_chunk and x._sft_mb != mb:
            raise ValueError('PP activation consumed by a different microbatch')
        return module(x), lambda output: (loss(output, mb), 0, {})

    inputs = []
    def forward(forward_step_func, data_iterator, model, num_microbatches, input_tensor,
                forward_data_store, config, cp_group_size=cp_size, collect_non_loss_data=False,
                checkpoint_activations_microbatch=None, is_first_microbatch=False,
                current_microbatch=None, vp_stage=None, is_last_stage=None, **kw):
        if current_microbatch is None:
            current_microbatch = sum(op == 'forward' for op, *_ in events)
        timing = phase_costs.phase('forward', current_microbatch) if phase_costs else contextlib.nullcontext()
        with timing, pipeline_microbatch(current_microbatch), torch.autograd.graph.saved_tensors_hooks(saved.pack, saved.unpack):
            if native_forward is None:
                first_chunk = _is_first_chunk(model, vp_stage)
                last_chunk = _is_last_chunk(model, vp_stage) if is_last_stage is None else is_last_stage
                x = source(current_microbatch) if first_chunk else input_tensor
                y = model(x)
                if last_chunk:
                    y = loss(y, current_microbatch)
                tokens = 0
            else:
                if is_last_stage is None:
                    is_last_stage = _is_last_chunk(model, vp_stage)
                inputs.clear()
                with patch.object(model, 'set_input_tensor', inputs.extend, create=True):
                    y, tokens = native_forward(forward_step_func or compute, data_iterator, model,
                                               num_microbatches, input_tensor, forward_data_store, config,
                                               cp_group_size, collect_non_loss_data, checkpoint_activations_microbatch,
                                               is_first_microbatch, current_microbatch, vp_stage, is_last_stage, **kw)
                inputs.clear()
        if comm.device.type == 'meta':
            y._sft_mb = current_microbatch
            if vp_stage is not None:
                y._sft_chunk = vp_stage
        live[id(y)] = (current_microbatch, vp_stage) if is_vpp else current_microbatch
        if is_vpp:
            events.append(('forward', current_microbatch, len(live), saved.live_bytes, vp_stage))
        else:
            events.append(('forward', current_microbatch, len(live), saved.live_bytes))
        return y, tokens

    def backward(input_tensor, output_tensor, output_tensor_grad, config):
        x, y, grad = input_tensor, output_tensor, output_tensor_grad
        entry = live.pop(id(y))
        batch, vp_stage = entry if is_vpp else (entry, None)
        first_chunk = comm.is_pp_first_stage and (vp_stage == 0 if is_vpp else True)
        timing = phase_costs.phase("backward", batch) if phase_costs else contextlib.nullcontext()
        with timing, pipeline_microbatch(batch):
            input_grad = helpers["backward_step"](x, y, grad, config)
        if comm.device.type == 'meta':
            if (grad if first_chunk else x)._sft_mb != batch:
                raise ValueError('Mismatched PP backward dependency')
            if not first_chunk:
                input_grad._sft_mb = batch
                if vp_stage is not None:
                    input_grad._sft_chunk = vp_stage
        if is_vpp:
            events.append(("backward", batch, len(live), saved.live_bytes, vp_stage))
        else:
            events.append(("backward", batch, len(live), saved.live_bytes))
        return input_grad

    name = "forward_backward_pipelining_with_interleaving" if is_vpp else "forward_backward_pipelining_without_interleaving"
    path = Path(schedule_path)
    class Groups:
        tp = None
        cp = SimpleNamespace(size=lambda: cp_size)

    class DeviceTorch:
        def __getattr__(self, key):
            return getattr(torch, key)

        @staticmethod
        def zeros(*args, **kwargs):
            if kwargs.get('device') == 'cuda':
                kwargs['device'] = 'cpu'
            return torch.zeros(*args, **kwargs)

    bindings = dict(get_model_config=lambda _: config, forward_step=forward, backward_step=backward,
                    ProcessGroupCollection=Groups, get_tensor_shapes=lambda **kw: [tensor_shape], torch=DeviceTorch())
    def invoke(schedule, groups):
        data_iter = [None] * vpp_size if is_vpp else None
        schedule(forward_step_func=compute, data_iterator=data_iter, model=model, num_microbatches=microbatches,
                 seq_length=tensor_shape[0] * cp_size, micro_batch_size=tensor_shape[1],
                 p2p_communicator=comm, pg_collection=groups)

    if 'megatron.core' in sys.modules:
        from megatron.core import parallel_state, pipeline_parallel
        from megatron.core.pipeline_parallel import schedules
        if Path(schedules.__file__).resolve() != path.resolve():
            raise ValueError('Loaded Megatron schedule does not belong to submitted tree')
        helpers = vars(schedules).copy()
        native_forward = helpers['forward_step']
        if program is not None:
            if is_vpp:
                _reconstruct_vpp(program, comm, config, models, forward, backward,
                                 helpers['deallocate_output_tensor'], microbatches)
            else:
                _reconstruct(program, comm, config, model, forward, backward,
                             helpers['deallocate_output_tensor'], microbatches)
        else:
            # Match Slime's actual selector. Patch the live phase boundaries (and
            # already imported aliases), not the code/globals of a named policy.
            groups = schedules.ProcessGroupCollection(tp=None, cp=Groups.cp, pp=comm.group)
            with contextlib.ExitStack() as stack:
                if not parallel_state.model_parallel_is_initialized():
                    stack.enter_context(patch.object(parallel_state, 'get_pipeline_model_parallel_world_size',
                                                     lambda: comm.total_stages))
                    stack.enter_context(patch.object(parallel_state, 'get_virtual_pipeline_model_parallel_world_size',
                                                     lambda: vpp_size))
                stack.enter_context(patch.object(schedules, 'torch', DeviceTorch()))
                def model_config(obj, *args, **kwargs):
                    if obj is model or (is_vpp and (obj is models or any(obj is m for m in models))):
                        return config
                    return helpers['get_model_config'](obj, *args, **kwargs)
                bindings['get_model_config'] = model_config
                names = ('forward_step', 'backward_step', 'get_model_config')
                aliases = {id(helpers[key]): bindings[key] for key in names}
                def framework_globals():
                    root = str(path.resolve().parents[4]) + '/'
                    for module in tuple(sys.modules.values()):
                        namespace = getattr(module, '__dict__', {})
                        filename = namespace.get('__file__')
                        if isinstance(filename, str) and filename.startswith(root):
                            yield module, namespace
                for module, namespace in framework_globals():
                    for attr, value in tuple(namespace.items()):
                        if id(value) in aliases:
                            stack.enter_context(patch.object(module, attr, aliases[id(value)]))
                try:
                    invoke(pipeline_parallel.get_forward_backward_func(), groups)
                finally:
                    # A module imported lazily by the selector may have cached a
                    # phase hook. Do not retain the warmup iteration's closures.
                    originals = {id(bindings[key]): helpers[key] for key in names}
                    for _, namespace in framework_globals():
                        for attr, value in tuple(namespace.items()):
                            if id(value) in originals:
                                namespace[attr] = originals[id(value)]
    else:
        # Standalone autograd diagnostics can run without installing Megatron.
        functions = {n.name: n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.FunctionDef)}
        helpers = {"torch": torch, "Variable": torch.autograd.Variable}
        body = [functions[key] for key in ("deallocate_output_tensor", "custom_backward", "backward_step")]
        exec(compile(ast.Module(body, type_ignores=[]), str(path), "exec",
                     flags=__future__.annotations.compiler_flag), helpers)
        ns = dict(bindings, contextlib=contextlib, MultiModuleProcessGroupCollection=type('MultiGroup', (), {}),
                  MultiModulePipelineCommunicator=type('MultiCommunicator', (), {}),
                  check_first_val_step=lambda *_: False, deallocate_output_tensor=helpers['deallocate_output_tensor'])
        exec(compile(ast.Module([functions[name]], type_ignores=[]), str(path), 'exec',
                     flags=__future__.annotations.compiler_flag), ns)
        invoke(ns[name], Groups())
    expected_mbs = sorted(list(range(microbatches)) * (vpp_size or 1))
    if any(sorted(mb for op, mb, *_ in events if op == kind) != expected_mbs
           for kind in ('forward', 'backward')):
        incomplete_work()
    if live or saved.live_bytes:
        raise RuntimeError("Pipeline schedule retained live microbatches or saved tensors")
    return events, saved.peak_bytes, comm.sent_bytes


def profile_stage(schedule_path, model, *args, **kwargs):
    """Run one entire pipeline iteration under one storage tracker, including all microbatches."""
    from torch.distributed._tools.mem_tracker import MemTracker

    tracker = MemTracker()
    # 1F1B has interleaved root forwards/backwards and candidates may invoke
    # nested torch.autograd.grad inside custom backward hooks. ModTracker's
    # per-module multi-grad hooks are unused here and incompatible with nested
    # autograd.grad, while MemTracker's TorchDispatchMode tracks all storages.
    tracker._mod_tracker = SimpleNamespace(
        is_bw=False,
        parents={"Global"},
        register_user_hooks=lambda *a, **kw: None,
        clear_user_hooks=lambda: None,
        __enter__=lambda: None,
        __exit__=lambda *a: None,
    )
    chunks = list(model) if isinstance(model, (list, tuple)) else [model]
    # Archived DDP exposes its parameter buckets through a list named buffers.
    roots = [chunk if callable(chunk.buffers) else chunk.module for chunk in chunks]
    tracker.track_external(
        *roots,
        *(p.main_grad for root in roots for p in root.parameters() if getattr(p, "main_grad", None) is not None),
    )
    device = next(chunks[0].parameters()).device
    initial = tracker.get_tracker_snapshot()[device]["Total"]
    with tracker:
        result = run_stage(schedule_path, model, *args, **kwargs)
    delta = tracker.get_tracker_snapshot("peak")[device]["Total"] - initial
    return result, delta
