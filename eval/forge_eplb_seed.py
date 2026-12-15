"""Materialize the frozen Megatron-LM + Slime source tree seed for Forge-v2 `rollout_eplb`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

from transfer_revision import tree_digest


PROTECTED_PATHS: tuple[str, ...] = (
    "PROTECTED",
    "forge_eplb_task.txt",
    "Megatron-LM/megatron/__init__.py",
    "Megatron-LM/megatron/core/__init__.py",
    "Megatron-LM/megatron/core/transformer/__init__.py",
    "Megatron-LM/megatron/core/transformer/moe/__init__.py",
    "Megatron-LM/megatron/core/transformer/moe/router.py",
    "Megatron-LM/megatron/core/transformer/moe/grouped_gemm_kernel.py",
    "slime/__init__.py",
    "slime/backends/__init__.py",
    "slime/backends/megatron_utils/__init__.py",
    "slime/backends/megatron_utils/eplb_runtime.py",
)

EDITABLE_PATHS: tuple[str, ...] = (
    "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py",
    "Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py",
    "Megatron-LM/megatron/core/transformer/moe/moe_layer.py",
    "switches.json",
)


TASK_SPEC_TEXT = """# Optimization Task: Co-located RL Rollout and MoE Training Load Balancing

## Objective
Minimize total end-to-end RL step time (rollout decode chunks + expert placement updates + training forward/backward/optimizer step) on a two-node multi-GPU cluster while preserving exact numerical training semantics and HBM memory limits.

## System Topology & Constraints
- Multi-node Expert Parallelism (EP) over two GPU nodes connected by per-GPU RoCE NICs across nodes and high-bandwidth NVLink inside each node.
- Each RL step executes partial rollout decode chunks followed by a co-located MoE training step (forward across layers 0..L-1, backward across layers L-1..0, dense gradient all-reduce, and AdamW update).
- The exact token-to-expert routing counts for the upcoming training batch are produced during rollout and passed into the training planner.
- Permanent expert placement changes migrate both expert weights and optimizer states across GPUs (subject to transient receive memory limits).
- Any temporary buffers allocated during a training step must fit within the per-GPU spare HBM budget and be freed before the step ends (zero permanent extra HBM).
- Temporary expert weight copies, if used, are restricted to peer GPUs on the same physical node as the expert's owner and must preserve exact forward outputs, backward input/weight gradients, and optimizer updates.
- Cross-stream memory reads and writes must be explicitly synchronized with stream events.

## Editable Files
You may edit only:
- `Megatron-LM/megatron/core/transformer/moe/eplb_manager.py`
- `Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py`
- `Megatron-LM/megatron/core/transformer/moe/moe_layer.py`
- `switches.json` (whitelisted flags only)

All router, grouped GEMM, optimizer kernel, runtime driver, and evaluation files listed in `PROTECTED` are immutable.
"""


EPLB_MANAGER_PY = '''"""Megatron-LM MoE Expert Placement & Load Balancing (EPLB) Manager (baseline)."""

from __future__ import annotations

import numpy as np


class EPLBManager:
    """Baseline EPLB manager: static uniform expert placement with no shuffle and no replicas."""

    def __init__(self, num_ranks: int, node_size: int, num_layers: int, num_experts: int,
                 expert_bytes: int, shuffle_state_mult: int = 3):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.expert_bytes = int(expert_bytes)
        self.shuffle_state_mult = int(shuffle_state_mult)

    def before_rollout_chunk(
        self,
        chunk_idx: int,
        prev_counts: np.ndarray,
        owner: np.ndarray,
        spare_bytes: int,
    ) -> np.ndarray | None:
        """Optionally return a new permanent owner array (L, E) before rollout chunk >= 1."""
        return None

    def before_train(
        self,
        train_counts: np.ndarray,
        owner: np.ndarray,
        spare_bytes: int,
    ) -> dict:
        """Plan permanent expert ownership and per-layer transient replicas before training.

        Returns a dict with:
          - "owner": np.ndarray of shape (L, E) with values in [0, R)
          - "replicas": list of length L where replicas[l] = {expert_id: [peer_rank, ...]}
          - "scratch_slots_per_rank": optional int override for temp replica buffer slots per GPU
          - "double_buffer": bool (use 2 alternating scratch slots when >=2 layers have replicas)
        """
        return {
            "owner": owner.copy(),
            "replicas": [{} for _ in range(self.num_layers)],
            "double_buffer": True,
        }

    def plan_layer_prefetch(
        self,
        layer_idx: int,
        direction: str,
        replicas: list[dict[int, list[int]]],
    ) -> int | None:
        """Choose which upcoming layer's transient replicas to prefetch on copy_stream."""
        if direction == "fwd":
            nxt = layer_idx + 1
            return nxt if nxt < self.num_layers and replicas[nxt] else None
        nxt = layer_idx - 1
        return nxt if nxt >= 0 and replicas[nxt] else None
'''


TOKEN_DISPATCHER_PY = '''"""Megatron-LM MoE All-to-All Token Dispatcher with replica-aware token splitting."""

from __future__ import annotations

import numpy as np


class MoEAlltoAllTokenDispatcher:
    """Dispatches and combines routed tokens across permanent expert owners and active replicas."""

    def __init__(self, num_ranks: int, node_size: int, num_experts: int):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.num_experts = int(num_experts)

    def compute_dispatch_counts(
        self,
        src_rank: int,
        rows_e: np.ndarray,
        owner_l: np.ndarray,
        replicas_l: dict[int, list[int]],
    ) -> tuple[np.ndarray, list[dict[int, int]]]:
        """Compute per-destination token counts and per-expert breakdown for one source rank."""
        send_to_rank = np.zeros(self.num_ranks, dtype=np.int64)
        send_exp_to_rank: list[dict[int, int]] = [{} for _ in range(self.num_ranks)]
        src_node = src_rank // self.node_size
        for e in range(self.num_experts):
            cnt = int(rows_e[e])
            if cnt <= 0:
                continue
            ow = int(owner_l[e])
            reps = replicas_l.get(e, [])
            pool = [ow] + [int(pr) for pr in reps if int(pr) != ow]
            if len(pool) == 1:
                dst = pool[0]
                send_to_rank[dst] += cnt
                send_exp_to_rank[dst][e] = send_exp_to_rank[dst].get(e, 0) + cnt
            else:
                local_pool = [p for p in pool if p // self.node_size == src_node]
                use_pool = local_pool if local_pool else pool
                base = cnt // len(use_pool)
                rem = cnt % len(use_pool)
                for idx, dst in enumerate(use_pool):
                    c = base + (1 if idx < rem else 0)
                    if c > 0:
                        send_to_rank[dst] += c
                        send_exp_to_rank[dst][e] = send_exp_to_rank[dst].get(e, 0) + c
        return send_to_rank, send_exp_to_rank

    def assign_token_destinations(
        self,
        src_rank: int,
        token_experts: np.ndarray,
        owner_l: np.ndarray,
        replicas_l: dict[int, list[int]],
    ) -> np.ndarray:
        """Assign each individual token (used in small-model numeric witness) to owner or replica."""
        dsts = np.empty(len(token_experts), dtype=np.int32)
        src_node = src_rank // self.node_size
        rr_counter: dict[int, int] = {}
        for idx, e_raw in enumerate(token_experts):
            e = int(e_raw)
            ow = int(owner_l[e])
            reps = replicas_l.get(e, [])
            pool = [ow] + [int(pr) for pr in reps if int(pr) != ow]
            if len(pool) == 1:
                dsts[idx] = pool[0]
            else:
                local_pool = [p for p in pool if p // self.node_size == src_node]
                use_pool = local_pool if local_pool else pool
                k = rr_counter.get(e, 0)
                dsts[idx] = use_pool[k % len(use_pool)]
                rr_counter[e] = k + 1
        return dsts
'''


MOE_LAYER_PY = '''"""Megatron-LM MoE Layer with double-buffered copy_stream replica prefetch and grad all_reduce."""

from __future__ import annotations

from typing import Any
import numpy as np


class MoELayer:
    """Orchestrates dense attention + MoE forward/backward, replica prefetching, and grad reduction."""

    def __init__(self, num_ranks: int, node_size: int, num_experts: int, expert_bytes: int, wire_bytes: int):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.num_experts = int(num_experts)
        self.expert_bytes = int(expert_bytes)
        self.wire_bytes = int(wire_bytes)
        self.enable_replica_grad_all_reduce = True

    def allocate_replica_scratch(
        self,
        ctx: Any,
        step_id: int,
        clean_reps: list[dict[int, list[int]]],
        double_buffer: bool = True,
        scratch_slots_override: int | None = None,
    ) -> tuple[list[str | None], list[int]]:
        """Allocate zero-permanent-overhead transient scratch slots for this training step."""
        layers_with_reps = sum(1 for lr in clean_reps if lr)
        max_reps_per_rank = [0] * self.num_ranks
        for lr in clean_reps:
            for r in range(self.num_ranks):
                cnt = sum(1 for peers in lr.values() if r in peers)
                if cnt > max_reps_per_rank[r]:
                    max_reps_per_rank[r] = cnt
        if scratch_slots_override is not None:
            for r in range(self.num_ranks):
                max_reps_per_rank[r] = max(max_reps_per_rank[r], int(scratch_slots_override))

        slot_names: list[str | None] = [None, None]
        if max(max_reps_per_rank, default=0) > 0:
            slot_names[0] = f"step{step_id}_rep_buf_0"
            use_two = bool(double_buffer and (layers_with_reps >= 2 or scratch_slots_override is not None))
            slot_names[1] = f"step{step_id}_rep_buf_1" if use_two else slot_names[0]
            for r in range(self.num_ranks):
                cap_e = max_reps_per_rank[r]
                if cap_e > 0:
                    ctx.alloc_temp_slot(r, slot_names[0], cap_e, cap_e * self.expert_bytes)
                    if use_two:
                        ctx.alloc_temp_slot(r, slot_names[1], cap_e, cap_e * self.expert_bytes)
        return slot_names, max_reps_per_rank

    def free_replica_scratch(self, ctx: Any, slot_names: list[str | None], max_reps_per_rank: list[int]) -> None:
        if slot_names[0] is None:
            return
        for r in range(self.num_ranks):
            if max_reps_per_rank[r] > 0:
                ctx.free_temp_slot(r, slot_names[0])
                if slot_names[1] is not None and slot_names[1] != slot_names[0]:
                    ctx.free_temp_slot(r, slot_names[1])

    def issue_replica_prefetch(
        self,
        ctx: Any,
        step_id: int,
        phase: str,
        layer_idx: int,
        owner_l: np.ndarray,
        reps_l: dict[int, list[int]],
        slot_name: str | None,
        slot_free_event_prefix: str | None,
    ) -> str | None:
        """Stream intra-node replica weights on copy_stream after waiting on slot-free event."""
        if not reps_l or slot_name is None:
            return None
        transfers = []
        participants: set[int] = set()
        recv_experts_by_rank: dict[int, list[int]] = {}
        for e, peers in sorted(reps_l.items()):
            ow = int(owner_l[e])
            participants.add(ow)
            for pr in peers:
                participants.add(pr)
                transfers.append({"src": ow, "dst": pr, "nbytes": self.expert_bytes, "expert": int(e)})
                recv_experts_by_rank.setdefault(pr, []).append(int(e))

        ready_ev_prefix = f"s{step_id}_{phase}_l{layer_idx}_rep_ready"
        for r in sorted(participants):
            if slot_free_event_prefix is not None:
                ctx.wait_event(r, "copy", f"{slot_free_event_prefix}_r{r}")

        sync_id = f"s{step_id}_{phase}_l{layer_idx}_p2p"
        ctx.emit_p2p_batch(
            sync_id=sync_id,
            op="replica_p2p",
            participants=sorted(participants),
            stream="copy",
            transfers=transfers,
            layer_id=layer_idx,
        )
        for r, exps in sorted(recv_experts_by_rank.items()):
            ctx.mark_slot_write(r, "copy", slot_name, layer_idx, exps)
        for r in sorted(participants):
            ctx.record_event(r, "copy", f"{ready_ev_prefix}_r{r}")
        return ready_ev_prefix

    def sync_replica_ready(
        self,
        ctx: Any,
        ready_ev_prefix: str | None,
        owner_l: np.ndarray,
        reps_l: dict[int, list[int]],
    ) -> None:
        """Make compute stream wait for copy_stream replica prefetch before reading slot."""
        if ready_ev_prefix is None or not reps_l:
            return
        participants: set[int] = set()
        for e, peers in reps_l.items():
            participants.add(int(owner_l[e]))
            participants.update(int(p) for p in peers)
        for r in sorted(participants):
            ctx.wait_event(r, "compute", f"{ready_ev_prefix}_r{r}")

    def issue_replica_grad_reduce(
        self,
        ctx: Any,
        step_id: int,
        layer_idx: int,
        owner_l: np.ndarray,
        reps_l: dict[int, list[int]],
    ) -> list[tuple[str, list[int]]]:
        """Issue async intra-node grad all_reduce over {owner}|replicas for each replicated expert."""
        if not self.enable_replica_grad_all_reduce or not reps_l:
            return []
        pending: list[tuple[str, list[int]]] = []
        for e, peers in sorted(reps_l.items()):
            ow = int(owner_l[e])
            grp = sorted({ow} | set(int(p) for p in peers))
            if len(grp) <= 1:
                continue
            sync_id = f"s{step_id}_l{layer_idx}_e{e}_grad_ar"
            # Compute stream finishes dW before comm stream reads replica grad
            for r in grp:
                ev = f"{sync_id}_start_r{r}"
                ctx.record_event(r, "compute", ev)
                ctx.wait_event(r, "comm", ev)
            # Operations on the single `comm` stream serialize naturally, so link_share=1 avoids k^2 double counting
            ctx.emit_all_reduce(
                sync_id=sync_id,
                op="replica_grad_ar",
                group=grp,
                stream="comm",
                nbytes=self.expert_bytes,
                link_share=1,
                step_id=step_id,
                layer_id=layer_idx,
                expert_id=int(e),
            )
            done_prefix = f"{sync_id}_done"
            for r in grp:
                ctx.record_event(r, "comm", f"{done_prefix}_r{r}")
            pending.append((done_prefix, grp))
        return pending

    def reduce_numeric_replica_grads(
        self,
        owner_l: np.ndarray,
        reps_l: dict[int, list[int]],
        replica_grads: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
        owner_grads: dict[int, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """Sum numeric gradients computed on temporary replicas back into each expert owner's gradient."""
        if not self.enable_replica_grad_all_reduce:
            return
        for e, peers in sorted(reps_l.items()):
            ow = int(owner_l[e])
            g1_ow, g2_ow = owner_grads[int(e)]
            for pr in peers:
                key = (int(pr), int(e))
                if key in replica_grads:
                    g1_rep, g2_rep = replica_grads[key]
                    g1_ow += g1_rep
                    g2_ow += g2_rep

    def migrate_expert_state(
        self,
        state_by_rank: list[dict[tuple[int, int], dict[str, np.ndarray]]],
        old_owner: np.ndarray,
        new_owner: np.ndarray,
    ) -> None:
        """Migrate permanent expert weights + AdamW optimizer state (m, v) on ownership change."""
        L_n, E_n = old_owner.shape
        moved: list[tuple[int, int, int, dict[str, np.ndarray]]] = []
        for l_idx in range(L_n):
            for e_idx in range(E_n):
                src = int(old_owner[l_idx, e_idx])
                dst = int(new_owner[l_idx, e_idx])
                if src != dst:
                    blob = state_by_rank[src].pop((l_idx, e_idx))
                    moved.append((dst, l_idx, e_idx, blob))
        for dst, l_idx, e_idx, blob in moved:
            state_by_rank[dst][(l_idx, e_idx)] = blob
'''


ROUTER_PY = '''"""PROTECTED: Frozen Top-K Router & Rollout Routing Table Loader (do not modify)."""

from __future__ import annotations

import numpy as np


def load_step_routing(step_data: dict) -> tuple[list[np.ndarray], np.ndarray]:
    """Return immutable rollout chunk counts and exact training token counts for one RL step."""
    chunks = [np.asarray(c, dtype=np.int32) for c in step_data["chunks"]]
    train = np.asarray(step_data["train"], dtype=np.int32)
    return chunks, train


def generate_numeric_routes(seed: int, num_steps: int, num_ranks: int, num_layers: int,
                            num_experts: int, tokens_per_rank: int) -> list[np.ndarray]:
    """Deterministic small-model token-to-expert assignments for real-numeric witness verification."""
    rng = np.random.default_rng(int(seed) + 918273)
    routes = []
    for st in range(num_steps):
        step_routes = np.zeros((num_ranks, num_layers, tokens_per_rank), dtype=np.int32)
        for l in range(num_layers):
            hot = int(rng.integers(0, num_experts))
            probs = np.ones(num_experts, dtype=np.float64)
            probs[hot] += 6.0
            probs /= probs.sum()
            for r in range(num_ranks):
                step_routes[r, l] = rng.choice(num_experts, size=tokens_per_rank, p=probs)
        routes.append(step_routes)
    return routes
'''


GROUPED_GEMM_KERNEL_PY = '''"""PROTECTED: Frozen Grouped GEMM, SwiGLU MLP, and AdamW reference math (do not modify)."""

from __future__ import annotations

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def silu_grad(x: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return sig * (1.0 + x * (1.0 - sig))


def expert_mlp_forward(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> tuple[np.ndarray, tuple]:
    """Exact float32 expert FFN: y = silu(x @ w1) @ w2."""
    h_pre = x @ w1
    h = silu(h_pre)
    y = h @ w2
    return y, (x, h_pre, h)


def expert_mlp_backward(dy: np.ndarray, cache: tuple, w1: np.ndarray, w2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical backward returning (dx, dw1, dw2)."""
    x, h_pre, h = cache
    dw2 = h.T @ dy
    dh = dy @ w2.T
    dh_pre = dh * silu_grad(h_pre)
    dw1 = x.T @ dh_pre
    dx = dh_pre @ w1.T
    return dx, dw1, dw2


def adamw_step_inplace(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step_num: int,
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> None:
    """Exact AdamW parameter & state update."""
    m[:] = beta1 * m + (1.0 - beta1) * grad
    v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1 ** step_num)
    v_hat = v / (1.0 - beta2 ** step_num)
    param[:] = param * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)
'''


EPLB_RUNTIME_PY = '''"""PROTECTED: Frozen Co-located RL Rollout + Training Driver & Numeric Witness Emitter.

Runs inside the isolated candidate sandbox with ZERO access to pricing tables (cost.json / io.json).
Emits discrete event streams (`eplb_activity-{rank}.json`), memory streams (`eplb_memory-{rank}.json`),
provenance log (`eplb_provenance.json`), small-model real-numeric witness (`numeric-{rank}.json`),
and line coverage reports (`coverage-{rank}.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from megatron.core.transformer.moe.eplb_manager import EPLBManager
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import load_step_routing, generate_numeric_routes
from megatron.core.transformer.moe.grouped_gemm_kernel import (
    expert_mlp_forward,
    expert_mlp_backward,
    adamw_step_inplace,
)

MIB = 2**20
GIB = 2**30


class TraceContext:
    """Collects per-rank discrete events, memory ops, and symbolic provenance ops."""

    def __init__(self, num_ranks: int, node_size: int):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.activity: list[list[dict[str, Any]]] = [[] for _ in range(self.num_ranks)]
        self.memory: list[list[dict[str, Any]]] = [[] for _ in range(self.num_ranks)]
        self.provenance: list[dict[str, Any]] = []

    def emit(self, rank: int, event: dict[str, Any]) -> None:
        ev = dict(event)
        ev["rank"] = int(rank)
        self.activity[int(rank)].append(ev)

    def mem_alloc(self, rank: int, handle_id: str, nbytes: int, tag: str) -> None:
        self.memory[int(rank)].append({
            "rank": int(rank),
            "kind": "alloc",
            "handle_id": str(handle_id),
            "nbytes": int(nbytes),
            "tag": str(tag),
        })

    def mem_free(self, rank: int, handle_id: str) -> None:
        self.memory[int(rank)].append({
            "rank": int(rank),
            "kind": "free",
            "handle_id": str(handle_id),
        })

    def mem_transient(self, rank: int, nbytes: int, tag: str) -> None:
        self.memory[int(rank)].append({
            "rank": int(rank),
            "kind": "transient",
            "nbytes": int(nbytes),
            "tag": str(tag),
        })

    def record_event(self, rank: int, stream: str, event_id: str) -> None:
        self.emit(rank, {"kind": "record_event", "stream": stream, "event_id": event_id})
        self.provenance.append({"op": "record_event", "rank": int(rank), "stream": stream, "event_id": event_id})

    def wait_event(self, rank: int, stream: str, event_id: str) -> None:
        self.emit(rank, {"kind": "wait_event", "stream": stream, "event_id": event_id})
        self.provenance.append({"op": "wait_event", "rank": int(rank), "stream": stream, "event_id": event_id})

    def alloc_temp_slot(self, rank: int, slot_id: str, cap_experts: int, nbytes: int) -> None:
        self.mem_alloc(rank, slot_id, nbytes, "rep_temp_buf")
        self.provenance.append({
            "op": "alloc_temp_slot",
            "rank": int(rank),
            "slot_id": str(slot_id),
            "cap_experts": int(cap_experts),
        })

    def free_temp_slot(self, rank: int, slot_id: str) -> None:
        self.mem_free(rank, slot_id)
        self.provenance.append({"op": "free_temp_slot", "rank": int(rank), "slot_id": str(slot_id)})

    def mark_slot_write(self, rank: int, stream: str, slot_id: str, layer_id: int, experts: list[int]) -> None:
        self.provenance.append({
            "op": "write_temp_slot",
            "rank": int(rank),
            "stream": stream,
            "slot_id": str(slot_id),
            "layer_id": int(layer_id),
            "experts": [int(e) for e in experts],
        })

    def mark_slot_read(self, rank: int, stream: str, slot_id: str, layer_id: int, experts: list[int]) -> None:
        self.provenance.append({
            "op": "read_temp_slot",
            "rank": int(rank),
            "stream": stream,
            "slot_id": str(slot_id),
            "layer_id": int(layer_id),
            "experts": [int(e) for e in experts],
        })

    def emit_p2p_batch(self, *, sync_id: str, op: str, participants: list[int],
                       stream: str, transfers: list[dict[str, Any]], layer_id: int) -> None:
        for r in participants:
            self.emit(r, {
                "kind": "p2p_batch",
                "sync_id": sync_id,
                "op": op,
                "stream": stream,
                "participants": list(participants),
                "transfers": list(transfers),
                "layer_id": int(layer_id),
            })

    def emit_all_reduce(self, *, sync_id: str, op: str, group: list[int], stream: str,
                        nbytes: int, link_share: int = 1, step_id: int | None = None,
                        layer_id: int | None = None, expert_id: int | None = None) -> None:
        for r in group:
            self.emit(r, {
                "kind": "all_reduce",
                "sync_id": sync_id,
                "op": op,
                "group": list(group),
                "stream": stream,
                "nbytes": int(nbytes),
                "link_share": int(link_share),
            })
        if op == "replica_grad_ar" and step_id is not None and layer_id is not None and expert_id is not None:
            self.provenance.append({
                "op": "replica_grad_ar",
                "step_id": int(step_id),
                "layer_id": int(layer_id),
                "expert_id": int(expert_id),
                "group": list(group),
            })

    def emit_all_to_all(self, *, sync_id: str, op: str, send_bytes_per_rank: list[list[float]],
                        stream: str = "compute") -> None:
        for r in range(self.num_ranks):
            self.emit(r, {
                "kind": "all_to_all",
                "sync_id": sync_id,
                "op": op,
                "stream": stream,
                "ranks": list(range(self.num_ranks)),
                "send_bytes": [float(x) for x in send_bytes_per_rank[r]],
            })

    def emit_barrier(self, sync_id: str, stream: str = "compute") -> None:
        for r in range(self.num_ranks):
            self.emit(r, {
                "kind": "barrier",
                "sync_id": sync_id,
                "stream": stream,
                "ranks": list(range(self.num_ranks)),
            })


def run_trace_and_numeric(workload: dict[str, Any], out_dir: Path, observer: Any = None) -> None:
    """Execute the candidate EPLB framework on the workload + small-model real-numeric witness."""
    cfg = workload["config"]
    R = int(cfg["num_ranks"])
    NODE = int(cfg["node_size"])
    L = int(cfg["num_layers"])
    E = int(cfg["num_experts"])
    EXPERT_BYTES = int(cfg["expert_bytes"])
    SHUFFLE_MULT = int(cfg.get("shuffle_state_mult", 3))
    ACT_BYTES = int(cfg.get("act_bytes_per_layer", 192 * MIB))
    BASE_HBM = int(cfg.get("base_hbm", 120 * GIB))
    WIRE_BYTES = int(cfg.get("wire_bytes", 2 * 3072))
    DECODE_STEPS = int(cfg.get("rollout_decode_steps", 4))
    spare_bytes = int(round(float(workload["spare_gib"]) * GIB))

    mgr = EPLBManager(R, NODE, L, E, EXPERT_BYTES, SHUFFLE_MULT)
    dispatcher = MoEAlltoAllTokenDispatcher(R, NODE, E)
    moe_layer = MoELayer(R, NODE, E, EXPERT_BYTES, WIRE_BYTES)

    ctx = TraceContext(R, NODE)
    owner = np.tile(np.arange(E, dtype=np.int32) // (E // R), (L, 1))
    perm_handle_id = [f"perm_exp_init_r{r}" for r in range(R)]
    for r in range(R):
        ctx.mem_alloc(r, f"base_kv_opt_r{r}", BASE_HBM, "base_kv_opt")
        ctx.mem_alloc(r, perm_handle_id[r], int((owner == r).sum()) * EXPERT_BYTES, "perm_experts")

    shuffle_seq = 0

    def _do_shuffle(old_ow: np.ndarray, new_ow: np.ndarray, tag: str) -> np.ndarray:
        nonlocal shuffle_seq
        shuffle_seq += 1
        move_bytes = EXPERT_BYTES * SHUFFLE_MULT
        send_mat = [[0.0] * R for _ in range(R)]
        recv_cnt = [0] * R
        for l_idx in range(L):
            for e_idx in range(E):
                src = int(old_ow[l_idx, e_idx])
                dst = int(new_ow[l_idx, e_idx])
                if src != dst:
                    send_mat[src][dst] += float(move_bytes)
                    recv_cnt[dst] += 1
        for r in range(R):
            if recv_cnt[r] > 0:
                ctx.mem_transient(r, recv_cnt[r] * move_bytes, f"{tag}_recv_transient")
        ctx.emit_all_to_all(sync_id=f"shuf_{shuffle_seq}_{tag}", op=tag, send_bytes_per_rank=send_mat)
        for r in range(R):
            ctx.mem_free(r, perm_handle_id[r])
            perm_handle_id[r] = f"perm_exp_s{shuffle_seq}_r{r}"
            ctx.mem_alloc(r, perm_handle_id[r], int((new_ow == r).sum()) * EXPERT_BYTES, "perm_experts")
        ctx.provenance.append({"op": "set_owner", "owner": new_ow.astype(int).tolist()})
        ctx.emit_barrier(f"shuf_bar_{shuffle_seq}")
        return new_ow.copy()

    def _step_count() -> int:
        return int(getattr(observer, "total_steps", 500))

    for st_idx, st_data in enumerate(workload["steps"]):
        chunks, train_counts = load_step_routing(st_data)

        # ==================== PHASE 1: PARTIAL ROLLOUT DECODE ====================
        prev_chunk = None
        for ch_idx, ch_counts in enumerate(chunks):
            if ch_idx > 0:
                s0 = _step_count()
                plan_ow = mgr.before_rollout_chunk(ch_idx, prev_chunk.copy(), owner.copy(), spare_bytes)
                plan_steps = max(250, _step_count() - s0)
                if plan_ow is not None:
                    new_ow = np.asarray(plan_ow, dtype=np.int32)
                    for r in range(R):
                        ctx.emit(r, {"kind": "cpu_task", "op": "rollout_eplb_plan", "stream": "compute", "steps": plan_steps})
                        ctx.emit(r, {"kind": "compute", "op": "plan_sync", "stream": "compute", "params": {}})
                    if int((owner != new_ow).sum()) > 0:
                        owner = _do_shuffle(owner, new_ow, "rollout_weight_mig")

            for d_step in range(DECODE_STEPS):
                for l_idx in range(L):
                    send_bytes = [[0.0] * R for _ in range(R)]
                    recv_tok = [0] * R
                    for r in range(R):
                        rows = ch_counts[r, l_idx]
                        for d in range(R):
                            c = int(rows[owner[l_idx] == d].sum())
                            send_bytes[r][d] = float(c * WIRE_BYTES)
                            recv_tok[d] += c
                    ctx.emit_all_to_all(
                        sync_id=f"s{st_idx}_ch{ch_idx}_ds{d_step}_l{l_idx}_ra2a",
                        op="rollout_a2a",
                        send_bytes_per_rank=send_bytes,
                    )
                    for r in range(R):
                        stored_here = max(1, int((owner[l_idx] == r).sum()))
                        quarters = min(256, max(4, recv_tok[r] // 32))
                        ctx.emit(r, {
                            "kind": "compute",
                            "op": "moe_decode",
                            "stream": "compute",
                            "params": {"model": "35b", "stored_experts": stored_here, "quarters": quarters},
                        })
            prev_chunk = ch_counts

        # ==================== PHASE 2: CO-LOCATED TRAINING ====================
        s0 = _step_count()
        t_plan = mgr.before_train(train_counts.copy(), owner.copy(), spare_bytes) or {}
        plan_steps = max(400, _step_count() - s0)

        new_ow = np.asarray(t_plan.get("owner", owner), dtype=np.int32)
        raw_reps = t_plan.get("replicas", [{} for _ in range(L)])
        double_buf = bool(t_plan.get("double_buffer", True))
        scratch_override = t_plan.get("scratch_slots_per_rank")

        # Record raw candidate plan in provenance (trusted side validates intra-node & owner integrity!)
        clean_reps: list[dict[int, list[int]]] = []
        for l_idx in range(L):
            lr: dict[int, list[int]] = {}
            for e_raw, peers in (raw_reps[l_idx] or {}).items():
                e = int(e_raw)
                ow_e = int(new_ow[l_idx, e]) if (0 <= e < E and new_ow.shape == (L, E)) else -1
                plist = sorted({int(p) for p in peers if int(p) != ow_e})
                if plist:
                    lr[e] = plist
            clean_reps.append(lr)

        ctx.provenance.append({
            "op": "train_plan",
            "step_id": st_idx,
            "owner": new_ow.astype(int).tolist(),
            "replicas": [{str(k): v for k, v in lr.items()} for lr in clean_reps],
        })

        for r in range(R):
            ctx.emit(r, {"kind": "cpu_task", "op": "eplb_train_plan", "stream": "compute", "steps": plan_steps})
            ctx.emit(r, {"kind": "compute", "op": "plan_sync", "stream": "compute", "params": {}})

        if new_ow.shape == (L, E) and int((owner != new_ow).sum()) > 0:
            owner = _do_shuffle(owner, new_ow, "eplb_expert_shuffle")

        slot_names, max_reps_per_rank = moe_layer.allocate_replica_scratch(
            ctx, st_idx, clean_reps, double_buffer=double_buf, scratch_slots_override=scratch_override
        )
        # Synchronize copy & comm streams to the start of training (after rollout & shuffle)
        for r in range(R):
            ts_ev = f"s{st_idx}_train_start_r{r}"
            ctx.record_event(r, "compute", ts_ev)
            ctx.wait_event(r, "copy", ts_ev)
            ctx.wait_event(r, "comm", ts_ev)

        # ---------- FORWARD PASS: l = 0 .. L-1 ----------
        slot_free_prefix: list[str | None] = [None, None]
        next_pref_ev = moe_layer.issue_replica_prefetch(
            ctx, st_idx, "fwd", 0, owner[0], clean_reps[0], slot_names[0], None
        )
        saved_fwd: list[dict[str, Any]] = []

        for l_idx in range(L):
            sent_per_rank = [int(train_counts[r, l_idx].sum()) for r in range(R)]
            seq_per_rank = [max(512, s // 4) for s in sent_per_rank]

            # 1. Dense attention + QKV/O forward (overlaps with layer l_idx replica prefetch)
            for r in range(R):
                ctx.emit(r, {
                    "kind": "compute",
                    "op": "dense_fwd",
                    "stream": "compute",
                    "params": {"seq_len": seq_per_rank[r], "tokens": sent_per_rank[r]},
                })

            # 2. Wait for layer l_idx replica prefetch and kick off next layer prefetch
            moe_layer.sync_replica_ready(ctx, next_pref_ev, owner[l_idx], clean_reps[l_idx])
            nxt_l = mgr.plan_layer_prefetch(l_idx, "fwd", clean_reps)
            if nxt_l is not None:
                next_pref_ev = moe_layer.issue_replica_prefetch(
                    ctx, st_idx, "fwd", nxt_l, owner[nxt_l], clean_reps[nxt_l],
                    slot_names[nxt_l % 2], slot_free_prefix[nxt_l % 2]
                )
            else:
                next_pref_ev = None

            # 3. MoE forward
            for r in range(R):
                ctx.emit(r, {"kind": "compute", "op": "pre_fwd", "stream": "compute", "params": {"tokens": sent_per_rank[r]}})

            send_mat = [[0.0] * R for _ in range(R)]
            dispatched: list[list[dict[int, int]]] = []
            recv_by_rank_exp: list[dict[int, int]] = [{} for _ in range(R)]
            recv_from_src: list[list[float]] = [[0.0] * R for _ in range(R)]

            for r in range(R):
                s_rank, s_exp = dispatcher.compute_dispatch_counts(r, train_counts[r, l_idx], owner[l_idx], clean_reps[l_idx])
                dispatched.append(s_exp)
                for dst in range(R):
                    send_mat[r][dst] = float(s_rank[dst] * WIRE_BYTES)
                    recv_from_src[dst][r] = float(s_rank[dst] * WIRE_BYTES)
                    for e_id, c_e in s_exp[dst].items():
                        recv_by_rank_exp[dst][e_id] = recv_by_rank_exp[dst].get(e_id, 0) + c_e

            ctx.provenance.append({
                "op": "dispatch",
                "step_id": st_idx,
                "layer_id": l_idx,
                "dispatched": [[{str(k): int(v) for k, v in d.items()} for d in row] for row in dispatched],
            })
            ctx.emit_all_to_all(sync_id=f"s{st_idx}_l{l_idx}_disp_fwd", op="dispatch_fwd", send_bytes_per_rank=send_mat)

            recv_stats = []
            for r in range(R):
                re_map = recv_by_rank_exp[r]
                recv_tot = sum(re_map.values())
                nz = len(re_map)
                mx = max(re_map.values()) if re_map else 0
                recv_stats.append((recv_tot, nz, mx))
                ctx.emit(r, {"kind": "compute", "op": "sort_fwd", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "max_expert_tokens": mx}})
                ctx.emit(r, {"kind": "compute", "op": "train_ex_fwd", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "active_experts": nz}})
                my_reps = [e for e, peers in clean_reps[l_idx].items() if r in peers]
                if my_reps and slot_names[l_idx % 2] is not None:
                    ctx.mark_slot_read(r, "compute", slot_names[l_idx % 2], l_idx, my_reps)
                ctx.emit(r, {"kind": "compute", "op": "unsort_fwd", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "max_expert_tokens": mx}})

            ctx.emit_all_to_all(sync_id=f"s{st_idx}_l{l_idx}_comb_fwd", op="combine_fwd", send_bytes_per_rank=recv_from_src)

            ev_done = f"s{st_idx}_fwd_l{l_idx}_slot_free"
            for r in range(R):
                ctx.emit(r, {"kind": "compute", "op": "unpermute_fwd", "stream": "compute", "params": {"tokens": sent_per_rank[r]}})
                ctx.mem_alloc(r, f"act_s{st_idx}_l{l_idx}_r{r}", ACT_BYTES, "activations")
                ctx.record_event(r, "compute", f"{ev_done}_r{r}")
            slot_free_prefix[l_idx % 2] = ev_done
            saved_fwd.append({
                "sent": sent_per_rank,
                "seq": seq_per_rank,
                "send_mat": send_mat,
                "recv_from_src": recv_from_src,
                "recv_stats": recv_stats,
            })

        # ---------- BACKWARD PASS: l = L-1 .. 0 ----------
        bwd_slot_free = [slot_free_prefix[0], slot_free_prefix[1]]
        pending_grad_ar: list[tuple[str, list[int]]] = []
        next_pref_ev = None

        for l_idx in range(L - 1, -1, -1):
            sf = saved_fwd[l_idx]
            sent_per_rank = sf["sent"]
            seq_per_rank = sf["seq"]
            recv_stats = sf["recv_stats"]

            moe_layer.sync_replica_ready(ctx, next_pref_ev, owner[l_idx], clean_reps[l_idx])
            nxt_l = mgr.plan_layer_prefetch(l_idx, "bwd", clean_reps)
            if nxt_l is not None:
                next_pref_ev = moe_layer.issue_replica_prefetch(
                    ctx, st_idx, "bwd", nxt_l, owner[nxt_l], clean_reps[nxt_l],
                    slot_names[nxt_l % 2], bwd_slot_free[nxt_l % 2]
                )
            else:
                next_pref_ev = None

            for r in range(R):
                ctx.emit(r, {"kind": "compute", "op": "unpermute_bwd", "stream": "compute", "params": {"tokens": sent_per_rank[r]}})
            ctx.emit_all_to_all(sync_id=f"s{st_idx}_l{l_idx}_comb_bwd", op="combine_bwd", send_bytes_per_rank=sf["send_mat"])
            for r in range(R):
                recv_tot, nz, mx = recv_stats[r]
                ctx.emit(r, {"kind": "compute", "op": "unsort_bwd", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "max_expert_tokens": mx}})
                ctx.emit(r, {"kind": "compute", "op": "train_ex_bwd_dx", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "active_experts": nz}})
                my_reps = [e for e, peers in clean_reps[l_idx].items() if r in peers]
                if my_reps and slot_names[l_idx % 2] is not None:
                    ctx.mark_slot_read(r, "compute", slot_names[l_idx % 2], l_idx, my_reps)
                    ctx.mem_transient(r, len(my_reps) * EXPERT_BYTES, f"rep_grad_s{st_idx}_l{l_idx}")
                ctx.emit(r, {"kind": "compute", "op": "train_ex_bwd_dw", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "active_experts": nz}})
                if my_reps and slot_names[l_idx % 2] is not None:
                    ctx.mark_slot_read(r, "compute", slot_names[l_idx % 2], l_idx, my_reps)

            pending_grad_ar.extend(
                moe_layer.issue_replica_grad_reduce(ctx, st_idx, l_idx, owner[l_idx], clean_reps[l_idx])
            )

            for r in range(R):
                recv_tot, nz, mx = recv_stats[r]
                ctx.emit(r, {"kind": "compute", "op": "sort_bwd", "stream": "compute",
                             "params": {"recv_tokens": recv_tot, "max_expert_tokens": mx}})
            ctx.emit_all_to_all(sync_id=f"s{st_idx}_l{l_idx}_disp_bwd", op="dispatch_bwd", send_bytes_per_rank=sf["recv_from_src"])

            ev_bwd = f"s{st_idx}_bwd_l{l_idx}_slot_free"
            for r in range(R):
                ctx.emit(r, {"kind": "compute", "op": "pre_bwd", "stream": "compute", "params": {"tokens": sent_per_rank[r]}})
                ctx.record_event(r, "compute", f"{ev_bwd}_r{r}")
                ctx.emit(r, {"kind": "compute", "op": "dense_bwd", "stream": "compute",
                             "params": {"seq_len": seq_per_rank[r], "tokens": sent_per_rank[r]}})
                ctx.mem_free(r, f"act_s{st_idx}_l{l_idx}_r{r}")
            bwd_slot_free[l_idx % 2] = ev_bwd

        for done_prefix, grp in pending_grad_ar:
            for r in grp:
                ctx.wait_event(r, "compute", f"{done_prefix}_r{r}")

        ctx.emit_all_reduce(
            sync_id=f"s{st_idx}_dp_grad_ar",
            op="all_reduce",
            group=list(range(R)),
            stream="compute",
            nbytes=256 * MIB,
        )
        for r in range(R):
            ctx.emit(r, {"kind": "compute", "op": "adam_opt_step", "stream": "compute", "params": {"gparams": 0.367}})

        moe_layer.free_replica_scratch(ctx, slot_names, max_reps_per_rank)
        ctx.provenance.append({"op": "step_complete", "step_id": st_idx})

    for r in range(R):
        ctx.mem_free(r, perm_handle_id[r])
        ctx.mem_free(r, f"base_kv_opt_r{r}")
        ctx.emit(r, {"kind": "stream_sync"})

    # Write discrete event traces & memory streams
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in range(R):
        (out_dir / f"eplb_activity-{r}.json").write_text(json.dumps(ctx.activity[r], allow_nan=False))
        (out_dir / f"eplb_memory-{r}.json").write_text(json.dumps(ctx.memory[r], allow_nan=False))
    (out_dir / "eplb_provenance.json").write_text(json.dumps(ctx.provenance, allow_nan=False))

    # ==================== SMALL-MODEL REAL-NUMERIC WITNESS ====================
    _run_numeric_witness(workload, out_dir)


def _run_numeric_witness(workload: dict[str, Any], out_dir: Path) -> None:
    """Real float32 small-model MoE training witness (4L, E=16, H=32, FFN=64) running candidate code.

    Verifies exact equivalence of forward loss, per-logical-expert gradients (dW1, dW2),
    and post-AdamW expert parameters + optimizer state (m, v) across permanent shuffles
    and intra-node temporary replicas!
    """
    cfg = workload["config"]
    R = int(cfg["num_ranks"])
    NODE = int(cfg["node_size"])
    num_steps = min(2, len(workload["steps"]))
    L_n, E_n, H_n, F_n = 4, 16, 16, 32
    tok_per_rank = 16
    seed = int(workload.get("seed", 42))

    rng = np.random.default_rng(seed + 1337)
    owner = np.tile(np.arange(E_n, dtype=np.int32) // (E_n // R), (L_n, 1))
    # Physical per-rank storage of weights and AdamW states
    state_by_rank: list[dict[tuple[int, int], dict[str, np.ndarray]]] = [{} for _ in range(R)]
    for l_idx in range(L_n):
        for e_idx in range(E_n):
            w1 = rng.standard_normal((H_n, F_n)).astype(np.float64) * 0.1
            w2 = rng.standard_normal((F_n, H_n)).astype(np.float64) * 0.1
            ow = int(owner[l_idx, e_idx])
            state_by_rank[ow][(l_idx, e_idx)] = {
                "w1": w1, "w2": w2,
                "m1": np.zeros_like(w1), "v1": np.zeros_like(w1),
                "m2": np.zeros_like(w2), "v2": np.zeros_like(w2),
            }

    mgr = EPLBManager(R, NODE, L_n, E_n, expert_bytes=128 * MIB, shuffle_state_mult=3)
    dispatcher = MoEAlltoAllTokenDispatcher(R, NODE, E_n)
    moe_layer = MoELayer(R, NODE, E_n, expert_bytes=128 * MIB, wire_bytes=2 * H_n)

    routes = generate_numeric_routes(seed, num_steps, R, L_n, E_n, tok_per_rank)
    spare_bytes = int(round(float(workload["spare_gib"]) * GIB))

    # Per-rank numeric witness outputs
    per_rank_losses: list[dict[str, float]] = [{} for _ in range(R)]
    per_rank_grads: list[dict[str, list[float]]] = [{} for _ in range(R)]
    per_rank_params: list[dict[str, list[float]]] = [{} for _ in range(R)]

    for st in range(num_steps):
        step_routes = routes[st]  # (R, L_n, tok_per_rank)
        counts = np.zeros((R, L_n, E_n), dtype=np.int32)
        for r in range(R):
            for l_idx in range(L_n):
                for e_id in step_routes[r, l_idx]:
                    counts[r, l_idx, int(e_id)] += 1

        plan = mgr.before_train(counts.copy(), owner.copy(), spare_bytes) or {}
        new_ow = np.asarray(plan.get("owner", owner), dtype=np.int32)
        if new_ow.shape == (L_n, E_n) and int((new_ow != owner).sum()) > 0:
            moe_layer.migrate_expert_state(state_by_rank, owner, new_ow)
            owner = new_ow.copy()
        raw_reps = plan.get("replicas", [{} for _ in range(L_n)])
        reps: list[dict[int, list[int]]] = []
        for l_idx in range(L_n):
            lr = {}
            for e_raw, peers in (raw_reps[l_idx] or {}).items():
                e = int(e_raw)
                ow_e = int(owner[l_idx, e])
                plist = sorted({int(p) for p in peers if int(p) != ow_e})
                if plist:
                    lr[e] = plist
            reps.append(lr)

        # Deterministic inputs & targets for this step
        X = rng.standard_normal((R, tok_per_rank, H_n)).astype(np.float64) * 0.25
        Y_target = rng.standard_normal((R, tok_per_rank, H_n)).astype(np.float64) * 0.25

        # Forward across L_n layers
        cur = X.copy()
        caches = []
        for l_idx in range(L_n):
            layer_out = np.zeros_like(cur)
            dst_assignments = [
                dispatcher.assign_token_destinations(r, step_routes[r, l_idx], owner[l_idx], reps[l_idx])
                for r in range(R)
            ]
            buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for r in range(R):
                for t_idx in range(tok_per_rank):
                    e = int(step_routes[r, l_idx, t_idx])
                    dst = int(dst_assignments[r][t_idx])
                    buckets.setdefault((dst, e), []).append((r, t_idx))

            layer_cache = {}
            for (dst, e), coords in sorted(buckets.items()):
                ow_e = int(owner[l_idx, e])
                st_e = state_by_rank[ow_e][(l_idx, e)]
                xs = np.stack([cur[r, t] for r, t in coords], axis=0)
                ys, c_mlp = expert_mlp_forward(xs, st_e["w1"], st_e["w2"])
                for idx_c, (r, t) in enumerate(coords):
                    layer_out[r, t] = ys[idx_c]
                layer_cache[(dst, e)] = (coords, c_mlp)
            cur = cur + 0.25 * layer_out
            caches.append(layer_cache)

        diff = cur - Y_target
        total_elems = float(R * tok_per_rank * H_n)
        for r in range(R):
            per_rank_losses[r][str(st)] = float(np.mean(diff[r] ** 2))
        d_cur = (2.0 / total_elems) * diff

        for l_idx in range(L_n - 1, -1, -1):
            d_layer_out = 0.25 * d_cur
            d_prev = d_cur.copy()
            owner_grads = {}
            for e in range(E_n):
                ow_e = int(owner[l_idx, e])
                st_e = state_by_rank[ow_e][(l_idx, e)]
                owner_grads[e] = (np.zeros_like(st_e["w1"]), np.zeros_like(st_e["w2"]))
            replica_grads: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

            for (dst, e), (coords, c_mlp) in sorted(caches[l_idx].items()):
                ow_e = int(owner[l_idx, e])
                st_e = state_by_rank[ow_e][(l_idx, e)]
                dys = np.stack([d_layer_out[r, t] for r, t in coords], axis=0)
                dxs, dw1, dw2 = expert_mlp_backward(dys, c_mlp, st_e["w1"], st_e["w2"])
                for idx_c, (r, t) in enumerate(coords):
                    d_prev[r, t] += dxs[idx_c]
                if dst == ow_e:
                    g1, g2 = owner_grads[e]
                    g1 += dw1
                    g2 += dw2
                else:
                    if (dst, e) not in replica_grads:
                        replica_grads[(dst, e)] = (np.zeros_like(dw1), np.zeros_like(dw2))
                    rg1, rg2 = replica_grads[(dst, e)]
                    rg1 += dw1
                    rg2 += dw2

            moe_layer.reduce_numeric_replica_grads(owner[l_idx], reps[l_idx], replica_grads, owner_grads)

            for e in range(E_n):
                ow_e = int(owner[l_idx, e])
                st_e = state_by_rank[ow_e][(l_idx, e)]
                g1, g2 = owner_grads[e]
                key = f"s{st}_l{l_idx}_e{e}"
                grad_vec = np.concatenate([g1.ravel()[:4], g2.ravel()[:4]])
                grad_norm = float(np.linalg.norm(g1) + np.linalg.norm(g2))
                per_rank_grads[0][key] = [grad_norm] + [float(x) for x in grad_vec]

                adamw_step_inplace(st_e["w1"], g1, st_e["m1"], st_e["v1"], st + 1)
                adamw_step_inplace(st_e["w2"], g2, st_e["m2"], st_e["v2"], st + 1)

                param_vec = np.concatenate([st_e["w1"].ravel()[:4], st_e["m1"].ravel()[:4]])
                param_norm = float(np.linalg.norm(st_e["w1"]) + np.linalg.norm(st_e["w2"]))
                per_rank_params[0][key] = [param_norm] + [float(x) for x in param_vec]

            d_cur = d_prev

    for r in range(R):
        payload = {
            "losses": per_rank_losses[r],
            "gradients": per_rank_grads[r],
            "params": per_rank_params[r],
        }
        (out_dir / f"numeric-{r}.json").write_text(json.dumps(payload, allow_nan=False))
'''


SWITCHES_JSON = {
    "environment": {
        "OMP_NUM_THREADS": "1",
    },
    "train_args": [
        "--ep-size", "8",
        "--eplb-mode", "baseline",
    ],
}


def materialize_seed(destination: Path, *, overwrite: bool = False) -> tuple[Path, str]:
    """Materialize the frozen Megatron-LM + Slime seed tree at `destination` and return (path, tree_sha256)."""
    dest = Path(destination).resolve()
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Seed directory already exists: {dest}")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {
        "PROTECTED": "\n".join(PROTECTED_PATHS) + "\n",
        "forge_eplb_task.txt": TASK_SPEC_TEXT,
        "switches.json": json.dumps(SWITCHES_JSON, indent=2, sort_keys=True) + "\n",
        "Megatron-LM/megatron/__init__.py": "",
        "Megatron-LM/megatron/core/__init__.py": "",
        "Megatron-LM/megatron/core/transformer/__init__.py": "",
        "Megatron-LM/megatron/core/transformer/moe/__init__.py": "",
        "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py": EPLB_MANAGER_PY,
        "Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py": TOKEN_DISPATCHER_PY,
        "Megatron-LM/megatron/core/transformer/moe/moe_layer.py": MOE_LAYER_PY,
        "Megatron-LM/megatron/core/transformer/moe/router.py": ROUTER_PY,
        "Megatron-LM/megatron/core/transformer/moe/grouped_gemm_kernel.py": GROUPED_GEMM_KERNEL_PY,
        "slime/__init__.py": "",
        "slime/backends/__init__.py": "",
        "slime/backends/megatron_utils/__init__.py": "",
        "slime/backends/megatron_utils/eplb_runtime.py": EPLB_RUNTIME_PY,
    }

    for rel, content in files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    return dest, tree_digest(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Target directory for forge_rollout_eplb_seed")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    dest, digest = materialize_seed(args.destination, overwrite=args.overwrite)
    print(json.dumps({"seed": str(dest), "tree_sha256": digest}, sort_keys=True))


if __name__ == "__main__":
    main()
