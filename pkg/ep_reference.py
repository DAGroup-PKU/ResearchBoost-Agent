"""Numerical CPU reference for historical BF16 normal and low-latency DeepEP paths.

Use small CPU payloads on a real Gloo process group to verify per-token
semantics independently of virtual network timing. Inputs to combine already
contain the locally weighted expert outputs, as in the serving worker.
"""
from contextlib import nullcontext
from dataclasses import dataclass, field
import torch
import torch.distributed as dist

from ep_layout import dispatch_layout


@dataclass
class RoutingHandle:
    source_rows: torch.Tensor
    outgoing: list[int]
    incoming: list[int]
    tokens: int
    group: object
    local_lanes: torch.Tensor = field(default=None, init=False)


class CompletedEvent:
    def current_stream_wait(self):
        return None


class ReferenceBuffer:
    def __init__(self, group, rank_to_node, *, pause_device_work=None):
        self.group = group
        self.nodes = tuple(rank_to_node)
        if len(self.nodes) != dist.get_world_size(group):
            raise ValueError("Topology must describe precisely the EP group")
        self._pause_device_work = pause_device_work
        self.dispatch_calls = 0
        self.cached_dispatch_calls = 0
        self.combine_calls = 0

    def _pause(self):
        return self._pause_device_work() if self._pause_device_work is not None else nullcontext()

    @staticmethod
    def capture():
        return CompletedEvent()

    def get_dispatch_layout(self, topk_idx, num_experts, previous_event=None, **kwargs):
        if previous_event is not None:
            previous_event.current_stream_wait()
        layout = dispatch_layout(topk_idx, num_experts, self.nodes)
        rdma = layout.tokens_per_node if len(set(self.nodes)) > 1 else None
        return (layout.tokens_per_rank, rdma, layout.tokens_per_expert,
                layout.token_in_rank, CompletedEvent())

    def exchange(self, data, outgoing, incoming):
        result = data.new_empty((sum(incoming), *data.shape[1:]))
        if data.device.type != "meta":
            dist.all_to_all_single(result, data.contiguous(), incoming, outgoing, group=self.group)
        return result

    def dispatch(self, x, *, handle=None, topk_idx=None, topk_weights=None, num_tokens_per_rank=None,
                 num_tokens_per_rdma_rank=None, is_token_in_rank=None, num_tokens_per_expert=None,
                 previous_event=None, async_finish=False, allocate_on_comm_stream=False,
                 expert_alignment=1, config=None):
        if previous_event is not None:
            previous_event.current_stream_wait()
        with self._pause():
            if handle is not None:
                if handle.group is not self.group or len(x) != handle.tokens:
                    raise ValueError("Cached dispatch handle does not match its input")
                self.cached_dispatch_calls += 1
                recv = self.exchange(x[handle.source_rows.to(x.device)], handle.outgoing, handle.incoming)
                return recv, None, None, None, handle, CompletedEvent()
            if x.device.type not in ("cpu", "meta") or x.ndim != 2 or topk_idx.shape != topk_weights.shape:
                raise ValueError("Expected CPU activations and matching top-k metadata")
            if expert_alignment < 1:
                raise ValueError("Expert alignment must be positive")
            self.dispatch_calls += 1
            outgoing = num_tokens_per_rank.tolist()
            incoming_tensor = torch.empty_like(num_tokens_per_rank)
            dist.all_to_all_single(incoming_tensor, num_tokens_per_rank, group=self.group)
            incoming = incoming_tensor.tolist()
            _, rows = torch.where(is_token_in_rank.T)
            handle = RoutingHandle(rows, outgoing, incoming, len(x), self.group)
            rx = self.exchange(x[rows.to(x.device)], outgoing, incoming)
            ids = self.exchange(topk_idx[rows], outgoing, incoming)
            weights = self.exchange(topk_weights[rows.to(topk_weights.device)], outgoing, incoming)
            per_rank = num_tokens_per_expert.numel() // len(self.nodes)
            local_ids = ids - dist.get_rank(self.group) * per_rank
            valid = (local_ids >= 0) & (local_ids < per_rank)
            counts = torch.bincount(local_ids[valid].long(), minlength=per_rank)
            counts = ((counts + expert_alignment - 1) // expert_alignment) * expert_alignment
            handle.local_lanes = valid
            return (rx, local_ids.masked_fill(~valid, -1), weights.masked_fill(~valid.to(weights.device), 0),
                    counts.tolist(), handle, CompletedEvent())

    def combine(self, x, handle, *, topk_weights=None, previous_event=None, async_finish=False,
                allocate_on_comm_stream=False, config=None):
        if previous_event is not None:
            previous_event.current_stream_wait()
        with self._pause():
            if handle.group is not self.group or len(x) != sum(handle.incoming):
                raise ValueError("Input and dispatch handle disagree")
            self.combine_calls += 1
            pieces = self.exchange(x, handle.incoming, handle.outgoing)
            out = x.new_zeros((handle.tokens, *x.shape[1:]))
            out.index_add_(0, handle.source_rows.to(x.device), pieces)
            merged_weights = None
            if topk_weights is not None:
                if topk_weights.shape != handle.local_lanes.shape:
                    raise ValueError("Router gradient must match dispatched token lanes")
                local = topk_weights.masked_fill(~handle.local_lanes.to(topk_weights.device), 0)
                returned = self.exchange(local, handle.incoming, handle.outgoing)
                merged_weights = x.new_zeros((handle.tokens, returned.shape[1]), dtype=returned.dtype)
                merged_weights.index_add_(0, handle.source_rows.to(x.device), returned)
            return out, merged_weights, CompletedEvent()

    def low_latency_dispatch(self, x, topk_idx, num_max_dispatch_tokens_per_rank,
                             num_experts, *, use_fp8=False, async_finish=False,
                             return_recv_hook=False):
        if use_fp8:
            raise NotImplementedError("FP8 wire format requires independent validation")
        if len(x) > num_max_dispatch_tokens_per_rank:
            raise ValueError("Sender exceeds per-rank dispatch capacity")
        dispatch_layout(topk_idx, num_experts, self.nodes)
        rank_count = len(self.nodes)
        slots = num_experts // rank_count
        row, lane = torch.where(topk_idx >= 0)
        experts = topk_idx[row, lane].long()
        destinations = experts // slots
        order = torch.argsort(destinations, stable=True)
        row, lane = row[order], lane[order]
        outgoing = torch.bincount(destinations, minlength=rank_count)
        incoming = torch.empty_like(outgoing)
        dist.all_to_all_single(incoming, outgoing, group=self.group)
        send, recv = outgoing.tolist(), incoming.tolist()
        rx = self.exchange(x[row], send, recv)
        local = self.exchange((experts[order] % slots), send, recv)
        capacity = rank_count * num_max_dispatch_tokens_per_rank
        counts = torch.bincount(local, minlength=slots)
        if torch.any(counts > capacity):
            raise ValueError("Expert receive capacity exceeded")
        packed = x.new_zeros((slots, capacity, x.shape[-1]))
        offsets = torch.empty_like(local)
        for expert in range(slots):
            positions = torch.where(local == expert)[0]
            offsets[positions] = torch.arange(len(positions))
        packed[local, offsets] = rx
        handle = LowLatencyHandle(row, send, recv, len(x), self.group, lane,
                                  local, offsets, topk_idx.clone())
        event = CompletedEvent()
        return packed, counts.to(torch.int32), handle, event, event.current_stream_wait if return_recv_hook else None

    def low_latency_combine(self, x, topk_idx, topk_weights, handle, *,
                            async_finish=False, return_recv_hook=False):
        if handle.group is not self.group or not torch.equal(topk_idx, handle.topk_idx):
            raise ValueError("Routing changed between dispatch and combine")
        pieces = self.exchange(x[handle.local, handle.offsets], handle.incoming,
                               handle.outgoing)
        weights = topk_weights[handle.source_rows, handle.lanes].unsqueeze(-1)
        out = torch.zeros((handle.tokens, x.shape[-1]), dtype=torch.float32)
        out.index_add_(0, handle.source_rows, pieces.float() * weights.float())
        event = CompletedEvent()
        return out.to(x.dtype), event, event.current_stream_wait if return_recv_hook else None


@dataclass
class LowLatencyHandle(RoutingHandle):
    lanes: torch.Tensor
    local: torch.Tensor
    offsets: torch.Tensor
    topk_idx: torch.Tensor
