"""Unified symbolic resource provenance & cross-stream RAW/WAR hazard verifier for Forge-v2.

Covers all three Forge-v2 tasks:
1. MoE permanent & temporary expert slots (rollout_eplb):
   - Zero permanent extra HBM (only L*E permanent experts; temp replica scratch freed per step)
   - Intra-node-only replication (PolicyViolationError on cross-node replica)
   - Exact token conservation across owner + active replicas
   - Cross-stream RAW/WAR/WAW event sync on double-buffered temp replica slots
   - Mandatory backward gradient all_reduce for every replicated expert
2. Compressed Delta tiered cache slots (mopd_delta):
   - Symbolic slot state machine (EMPTY -> LOADING -> COMPRESSED -> READY)
   - Cross-stream RAW/WAR sync before scoring or eviction
   - Strict K_HBM / K_DRAM slot caps
3. Disaggregated P/D/F KV blocks (pd_switch):
   - Prefill -> Decode causality, live KV migration/offload before role switch
   - Cross-stream RAW/WAR sync for KV transfer and HiCache PCIe offload
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from forge_cluster_pricer import MemoryLimitError


class ProvenanceError(ValueError):
    """Fail-closed correctness/provenance error (maps to incorrect_output)."""


class PolicyViolationError(ValueError):
    """Fail-closed policy violation (maps to invalid_candidate)."""


class StreamOrderTracker:
    """Per-rank vector-clock happens-before tracker across CUDA streams."""

    def __init__(self, num_ranks: int):
        self.num_ranks = int(num_ranks)
        # clock[rank][stream] -> {other_stream: highest_seq_known_complete}
        self._clock: list[dict[str, dict[str, int]]] = [defaultdict(dict) for _ in range(self.num_ranks)]
        # seq[rank][stream] -> latest sequence number issued on stream
        self._seq: list[dict[str, int]] = [defaultdict(int) for _ in range(self.num_ranks)]
        # recorded[rank][event_id] -> snapshot vector clock
        self._events: list[dict[str, dict[str, int]]] = [{} for _ in range(self.num_ranks)]

    def _merge(self, target: dict[str, int], source: dict[str, int]) -> None:
        for s_name, seq in source.items():
            if seq > target.get(s_name, 0):
                target[s_name] = seq

    def issue(self, rank: int, stream: str) -> tuple[str, int]:
        self._seq[rank][stream] += 1
        seq = self._seq[rank][stream]
        self._clock[rank][stream][stream] = seq
        return stream, seq

    def record_event(self, rank: int, stream: str, event_id: str) -> None:
        # Ensure current stream has a snapshot of its own latest op and merged dependencies
        snap = dict(self._clock[rank][stream])
        snap[stream] = max(snap.get(stream, 0), self._seq[rank][stream])
        self._events[rank][str(event_id)] = snap

    def wait_event(self, rank: int, stream: str, event_id: str) -> None:
        eid = str(event_id)
        if eid not in self._events[rank]:
            raise ProvenanceError(f"Rank {rank} stream '{stream}' waited on unrecorded event '{eid}'")
        self._merge(self._clock[rank][stream], self._events[rank][eid])

    def stream_sync(self, rank: int) -> None:
        merged: dict[str, int] = {}
        for s_name, seq in self._seq[rank].items():
            merged[s_name] = max(merged.get(s_name, 0), seq)
        for clk in self._clock[rank].values():
            self._merge(merged, clk)
        for s_name in list(self._clock[rank].keys()) or ["compute"]:
            self._clock[rank][s_name] = dict(merged)

    def barrier(self, ranks: list[int], stream: str = "compute") -> None:
        # A barrier on a stream does not magically synchronize OTHER streams unless synced,
        # but it advances each rank's participating stream sequence.
        for r in ranks:
            self.issue(r, stream)

    def happens_before(self, rank: int, prev_stream: str, prev_seq: int, cur_stream: str) -> bool:
        if prev_stream == cur_stream:
            return self._seq[rank][cur_stream] >= prev_seq
        return self._clock[rank][cur_stream].get(prev_stream, 0) >= prev_seq


@dataclass
class BufferScoreboard:
    """Tracks last writer and active readers of a memory buffer/slot for RAW/WAR/WAW checks."""

    buf_id: str
    last_write: tuple[str, int] | None = None
    readers: list[tuple[str, int]] = field(default_factory=list)

    def check_and_write(self, tracker: StreamOrderTracker, rank: int, stream: str) -> tuple[str, int]:
        if self.last_write is not None:
            ws, wseq = self.last_write
            if not tracker.happens_before(rank, ws, wseq, stream):
                raise ProvenanceError(
                    f"WAW hazard on rank {rank} buffer '{self.buf_id}': write on stream '{stream}' "
                    f"did not synchronize with prior write on stream '{ws}' (seq {wseq})"
                )
        for rs, rseq in self.readers:
            if not tracker.happens_before(rank, rs, rseq, stream):
                raise ProvenanceError(
                    f"WAR hazard on rank {rank} buffer '{self.buf_id}': overwrite on stream '{stream}' "
                    f"did not synchronize with prior read on stream '{rs}' (seq {rseq})"
                )
        pos = tracker.issue(rank, stream)
        self.last_write = pos
        self.readers = []
        return pos

    def check_and_read(self, tracker: StreamOrderTracker, rank: int, stream: str) -> tuple[str, int]:
        if self.last_write is None:
            raise ProvenanceError(f"Uninitialized read on rank {rank} buffer '{self.buf_id}' (never written)")
        ws, wseq = self.last_write
        if not tracker.happens_before(rank, ws, wseq, stream):
            raise ProvenanceError(
                f"RAW hazard on rank {rank} buffer '{self.buf_id}': read on stream '{stream}' "
                f"did not wait for write on stream '{ws}' (seq {wseq})"
            )
        pos = tracker.issue(rank, stream)
        self.readers.append(pos)
        return pos


# ==============================================================================
# 1. MoE Permanent & Temporary Expert Slot Provenance (rollout_eplb)
# ==============================================================================


@dataclass
class TempExpertSlot:
    slot_id: str
    capacity_experts: int
    layer_id: int | None = None
    experts: set[int] = field(default_factory=set)
    board: BufferScoreboard = field(default_factory=lambda: BufferScoreboard(""))

    def __post_init__(self):
        if not self.board.buf_id:
            self.board = BufferScoreboard(self.slot_id)


class MoEExpertProvenance:
    """Symbolic verifier for rollout_eplb expert ownership, replicas, token conservation & hazards."""

    def __init__(self, *, num_ranks: int, node_size: int, num_layers: int, num_experts: int,
                 expert_bytes: int, spare_bytes: int):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.expert_bytes = int(expert_bytes)
        self.spare_bytes = int(spare_bytes)
        self.tracker = StreamOrderTracker(self.num_ranks)
        # Permanent owner[l][e] -> rank
        self.owner: list[list[int]] = [
            [e // (self.num_experts // self.num_ranks) for e in range(self.num_experts)]
            for _ in range(self.num_layers)
        ]
        # Per-rank active temporary replica slots
        self.temp_slots: list[dict[str, TempExpertSlot]] = [{} for _ in range(self.num_ranks)]
        # Expected replica grad all-reduces per (step, layer, expert) -> expected frozenset(group)
        self.expected_grad_ar: dict[tuple[int, int, int], frozenset[int]] = {}
        self.observed_grad_ar: dict[tuple[int, int, int], frozenset[int]] = {}

    def verify_owner_table(self, owner: list[list[int]]) -> None:
        if len(owner) != self.num_layers:
            raise PolicyViolationError(f"Expected {self.num_layers} layers in owner table, got {len(owner)}")
        for l_idx, row in enumerate(owner):
            if len(row) != self.num_experts:
                raise PolicyViolationError(f"Layer {l_idx}: expected {self.num_experts} experts, got {len(row)}")
            for e_idx, r in enumerate(row):
                if type(r) is not int or not (0 <= r < self.num_ranks):
                    raise PolicyViolationError(f"Invalid owner rank {r!r} for layer {l_idx} expert {e_idx}")
        self.owner = [list(row) for row in owner]

    def verify_replica_plan(self, step_id: int, layer_id: int, owner_l: list[int],
                            replicas_l: dict[int, list[int]]) -> dict[int, list[int]]:
        """Validate intra-node-only replicas and register mandatory backward grad all_reduce groups."""
        clean: dict[int, list[int]] = {}
        for e_raw, peers in (replicas_l or {}).items():
            e = int(e_raw)
            if not (0 <= e < self.num_experts):
                raise PolicyViolationError(f"Invalid replica expert id {e}")
            ow = int(owner_l[e])
            valid_peers = []
            for pr_raw in peers:
                pr = int(pr_raw)
                if not (0 <= pr < self.num_ranks):
                    raise PolicyViolationError(f"Invalid replica peer rank {pr}")
                if pr == ow:
                    continue
                if pr // self.node_size != ow // self.node_size:
                    raise PolicyViolationError(
                        f"Cross-node replication forbidden: step {step_id} layer {layer_id} "
                        f"expert {e} owner rank {ow} (node {ow // self.node_size}) -> "
                        f"peer rank {pr} (node {pr // self.node_size})"
                    )
                valid_peers.append(pr)
            if valid_peers:
                uniq = sorted(set(valid_peers))
                clean[e] = uniq
                self.expected_grad_ar[(step_id, layer_id, e)] = frozenset({ow} | set(uniq))
        return clean

    def alloc_temp_slot(self, rank: int, slot_id: str, capacity_experts: int) -> None:
        if slot_id in self.temp_slots[rank]:
            raise ProvenanceError(f"Rank {rank} duplicate temp slot allocation '{slot_id}'")
        if capacity_experts * self.expert_bytes > self.spare_bytes:
            raise MemoryLimitError(
                f"Rank {rank} temp slot '{slot_id}' ({capacity_experts * self.expert_bytes} B) "
                f"exceeds spare HBM budget ({self.spare_bytes} B)"
            )
        self.temp_slots[rank][slot_id] = TempExpertSlot(slot_id=slot_id, capacity_experts=int(capacity_experts))

    def free_temp_slot(self, rank: int, slot_id: str) -> None:
        if slot_id not in self.temp_slots[rank]:
            raise ProvenanceError(f"Rank {rank} freed unknown temp slot '{slot_id}'")
        del self.temp_slots[rank][slot_id]

    def write_temp_slot(self, rank: int, stream: str, slot_id: str, layer_id: int, experts: list[int]) -> None:
        slot = self.temp_slots[rank].get(slot_id)
        if slot is None:
            raise ProvenanceError(f"Rank {rank} wrote unallocated temp slot '{slot_id}'")
        if len(set(experts)) > slot.capacity_experts:
            raise MemoryLimitError(
                f"Rank {rank} temp slot '{slot_id}' overflow: {len(set(experts))} > {slot.capacity_experts} experts"
            )
        slot.board.check_and_write(self.tracker, rank, stream)
        slot.layer_id = int(layer_id)
        slot.experts = set(int(e) for e in experts)

    def read_temp_slot(self, rank: int, stream: str, slot_id: str, layer_id: int, needed_experts: list[int]) -> None:
        slot = self.temp_slots[rank].get(slot_id)
        if slot is None:
            raise ProvenanceError(f"Rank {rank} read unallocated temp slot '{slot_id}'")
        slot.board.check_and_read(self.tracker, rank, stream)
        if slot.layer_id != int(layer_id):
            raise ProvenanceError(
                f"Rank {rank} temp slot '{slot_id}' holds layer {slot.layer_id}, expected layer {layer_id}"
            )
        missing = set(int(e) for e in needed_experts) - slot.experts
        if missing:
            raise ProvenanceError(
                f"Rank {rank} temp slot '{slot_id}' missing replica experts {sorted(missing)} for layer {layer_id}"
            )

    def verify_token_conservation(
        self,
        step_id: int,
        layer_id: int,
        expected_counts_r_e: list[list[int]],
        dispatched_src_dst_exp: list[list[dict[int, int]]],
        owner_l: list[int],
        replicas_l: dict[int, list[int]],
    ) -> None:
        """Verify exact token conservation across owner + active replicas for every (src_rank, expert)."""
        for src in range(self.num_ranks):
            acc = defaultdict(int)
            for dst in range(self.num_ranks):
                for e_raw, cnt in dispatched_src_dst_exp[src][dst].items():
                    e = int(e_raw)
                    c = int(cnt)
                    if c < 0:
                        raise ProvenanceError(f"Negative token count {c} at step {step_id} layer {layer_id}")
                    if c == 0:
                        continue
                    valid_holders = {int(owner_l[e])} | set(replicas_l.get(e, []))
                    if dst not in valid_holders:
                        raise ProvenanceError(
                            f"Step {step_id} layer {layer_id}: rank {src} dispatched {c} tokens of expert {e} "
                            f"to rank {dst}, which does not hold owner/replica (holders={sorted(valid_holders)})"
                        )
                    acc[e] += c
            for e in range(self.num_experts):
                want = int(expected_counts_r_e[src][e])
                got = int(acc.get(e, 0))
                if got != want:
                    raise ProvenanceError(
                        f"Token conservation violated at step {step_id} layer {layer_id} "
                        f"src={src} expert={e}: expected {want}, dispatched {got}"
                    )

    def record_replica_grad_ar(self, step_id: int, layer_id: int, expert_id: int, group: list[int]) -> None:
        key = (int(step_id), int(layer_id), int(expert_id))
        self.observed_grad_ar[key] = frozenset(int(r) for r in group)

    def verify_step_complete(self, step_id: int) -> None:
        # 1. Zero permanent extra HBM: all temporary replica slots must be freed before step ends
        for r in range(self.num_ranks):
            if self.temp_slots[r]:
                raise ProvenanceError(
                    f"Step {step_id} rank {r} leaked temporary replica slots {sorted(self.temp_slots[r])}: "
                    f"violates zero permanent extra HBM invariant"
                )
        # 2. Every replicated expert in this step must have completed exact grad all_reduce over {owner}|replicas
        for key, expected_grp in self.expected_grad_ar.items():
            if key[0] != step_id:
                continue
            got_grp = self.observed_grad_ar.get(key)
            if got_grp != expected_grp:
                raise ProvenanceError(
                    f"Step {step_id} layer {key[1]} expert {key[2]}: replica grad all_reduce mismatch "
                    f"(expected group={sorted(expected_grp)}, observed={sorted(got_grp) if got_grp else None})"
                )


# ==============================================================================
# 2. Compressed Delta Tiered Cache Slot Provenance (mopd_delta)
# ==============================================================================


@dataclass
class DeltaSlotState:
    slot_id: str
    tier: str  # "hbm" or "dram"
    teacher_id: int | None = None
    status: str = "EMPTY"  # EMPTY | LOADING | COMPRESSED | READY
    board: BufferScoreboard = field(default_factory=lambda: BufferScoreboard(""))

    def __post_init__(self):
        if not self.board.buf_id:
            self.board = BufferScoreboard(f"{self.tier}:{self.slot_id}")


class DeltaSlotProvenance:
    """Symbolic verifier for mopd_delta HBM/DRAM tiered slots and RAW/WAR sync."""

    def __init__(self, *, num_ranks: int, k_hbm: int, k_dram: int):
        self.num_ranks = int(num_ranks)
        self.k_hbm = int(k_hbm)
        self.k_dram = int(k_dram)
        self.tracker = StreamOrderTracker(self.num_ranks)
        self.hbm_slots: list[dict[str, DeltaSlotState]] = [{} for _ in range(self.num_ranks)]
        self.dram_slots: list[dict[str, DeltaSlotState]] = [{} for _ in range(self.num_ranks)]

    def _table(self, rank: int, tier: str) -> tuple[dict[str, DeltaSlotState], int]:
        if tier == "hbm":
            return self.hbm_slots[rank], self.k_hbm
        if tier == "dram":
            return self.dram_slots[rank], self.k_dram
        raise ProvenanceError(f"Unknown Delta tier '{tier}'")

    def load_compressed(self, rank: int, stream: str, tier: str, slot_id: str, teacher_id: int) -> None:
        table, cap = self._table(rank, tier)
        if slot_id not in table:
            if len(table) >= cap:
                raise MemoryLimitError(f"Rank {rank} tier '{tier}' exceeded slot cap {cap}")
            table[slot_id] = DeltaSlotState(slot_id=slot_id, tier=tier)
        st = table[slot_id]
        st.board.check_and_write(self.tracker, rank, stream)
        st.teacher_id = int(teacher_id)
        st.status = "COMPRESSED"

    def decompress_ready(self, rank: int, stream: str, slot_id: str, teacher_id: int) -> None:
        st = self.hbm_slots[rank].get(slot_id)
        if st is None or st.status != "COMPRESSED" or st.teacher_id != int(teacher_id):
            raise ProvenanceError(
                f"Rank {rank} cannot decompress HBM slot '{slot_id}' for teacher {teacher_id} "
                f"(state={st.status if st else None}, teacher={st.teacher_id if st else None})"
            )
        st.board.check_and_read(self.tracker, rank, stream)
        st.board.check_and_write(self.tracker, rank, stream)
        st.status = "READY"

    def score_read(self, rank: int, stream: str, slot_id: str, teacher_id: int) -> None:
        st = self.hbm_slots[rank].get(slot_id)
        if st is None or st.status != "READY" or st.teacher_id != int(teacher_id):
            raise ProvenanceError(
                f"Rank {rank} scored unready/wrong teacher {teacher_id} in HBM slot '{slot_id}' "
                f"(state={st.status if st else None}, teacher={st.teacher_id if st else None})"
            )
        st.board.check_and_read(self.tracker, rank, stream)

    def evict(self, rank: int, stream: str, tier: str, slot_id: str) -> None:
        table, _ = self._table(rank, tier)
        st = table.get(slot_id)
        if st is None:
            raise ProvenanceError(f"Rank {rank} evicted nonexistent {tier} slot '{slot_id}'")
        st.board.check_and_write(self.tracker, rank, stream)
        del table[slot_id]


# ==============================================================================
# 3. Disaggregated P/D/F KV Block Provenance (pd_switch)
# ==============================================================================


@dataclass
class KVBlockState:
    req_id: str
    rank: int
    status: str  # ALLOC | PREFILLED | DECODING | MIGRATING | OFFLOADED | FREED
    nbytes: int
    board: BufferScoreboard


class KVBlockProvenance:
    """Symbolic verifier for pd_switch KV causality, migration/offload, and role-switch safety."""

    def __init__(self, *, num_ranks: int, kv_cap_bytes: int):
        self.num_ranks = int(num_ranks)
        self.kv_cap_bytes = int(kv_cap_bytes)
        self.tracker = StreamOrderTracker(self.num_ranks)
        self.blocks: dict[str, KVBlockState] = {}
        self.rank_bytes: list[int] = [0] * self.num_ranks

    def prefill(self, req_id: str, rank: int, stream: str, nbytes: int) -> None:
        if req_id in self.blocks and self.blocks[req_id].status != "FREED":
            raise ProvenanceError(f"Duplicate live KV prefill for req '{req_id}'")
        if self.rank_bytes[rank] + nbytes > self.kv_cap_bytes:
            raise MemoryLimitError(f"Rank {rank} KV cache capacity exceeded during prefill of '{req_id}'")
        board = BufferScoreboard(f"kv:{req_id}")
        board.check_and_write(self.tracker, rank, stream)
        self.blocks[req_id] = KVBlockState(req_id=req_id, rank=rank, status="PREFILLED", nbytes=int(nbytes), board=board)
        self.rank_bytes[rank] += int(nbytes)

    def decode_step(self, req_id: str, rank: int, stream: str, delta_bytes: int = 0) -> None:
        st = self.blocks.get(req_id)
        if st is None or st.rank != rank or st.status not in ("PREFILLED", "DECODING"):
            raise ProvenanceError(
                f"Cannot decode req '{req_id}' on rank {rank} "
                f"(status={st.status if st else None}, owner={st.rank if st else None})"
            )
        if self.rank_bytes[rank] + delta_bytes > self.kv_cap_bytes:
            raise MemoryLimitError(f"Rank {rank} KV cache capacity exceeded during decode of '{req_id}'")
        st.board.check_and_read(self.tracker, rank, stream)
        st.board.check_and_write(self.tracker, rank, stream)
        st.status = "DECODING"
        st.nbytes += int(delta_bytes)
        self.rank_bytes[rank] += int(delta_bytes)

    def migrate(self, req_id: str, src_rank: int, dst_rank: int, src_stream: str, dst_stream: str) -> None:
        st = self.blocks.get(req_id)
        if st is None or st.rank != src_rank or st.status not in ("PREFILLED", "DECODING"):
            raise ProvenanceError(f"Invalid KV migration for req '{req_id}' from rank {src_rank} -> {dst_rank}")
        if self.rank_bytes[dst_rank] + st.nbytes > self.kv_cap_bytes:
            raise MemoryLimitError(f"Destination rank {dst_rank} KV capacity exceeded migrating '{req_id}'")
        st.board.check_and_read(self.tracker, src_rank, src_stream)
        self.rank_bytes[src_rank] -= st.nbytes
        new_board = BufferScoreboard(f"kv:{req_id}")
        new_board.check_and_write(self.tracker, dst_rank, dst_stream)
        st.rank = dst_rank
        st.board = new_board
        self.rank_bytes[dst_rank] += st.nbytes

    def offload(self, req_id: str, rank: int, stream: str) -> None:
        st = self.blocks.get(req_id)
        if st is None or st.rank != rank or st.status not in ("PREFILLED", "DECODING"):
            raise ProvenanceError(f"Invalid KV offload for req '{req_id}' on rank {rank}")
        st.board.check_and_read(self.tracker, rank, stream)
        self.rank_bytes[rank] -= st.nbytes
        st.status = "OFFLOADED"

    def reload(self, req_id: str, rank: int, stream: str) -> None:
        st = self.blocks.get(req_id)
        if st is None or st.status != "OFFLOADED":
            raise ProvenanceError(f"Cannot reload non-offloaded req '{req_id}'")
        if self.rank_bytes[rank] + st.nbytes > self.kv_cap_bytes:
            raise MemoryLimitError(f"Rank {rank} KV capacity exceeded reloading '{req_id}'")
        st.rank = rank
        st.board = BufferScoreboard(f"kv:{req_id}")
        st.board.check_and_write(self.tracker, rank, stream)
        self.rank_bytes[rank] += st.nbytes
        st.status = "DECODING"

    def free(self, req_id: str, rank: int, stream: str) -> None:
        st = self.blocks.get(req_id)
        if st is None or st.status == "FREED":
            raise ProvenanceError(f"Double/unknown KV free for req '{req_id}'")
        if st.status != "OFFLOADED":
            if st.rank != rank:
                raise ProvenanceError(f"Rank {rank} tried to free req '{req_id}' owned by rank {st.rank}")
            st.board.check_and_write(self.tracker, rank, stream)
            self.rank_bytes[rank] -= st.nbytes
        st.status = "FREED"

    def check_role_switch_safe(self, rank: int) -> None:
        """Role switch requires all live KV blocks on that rank to be drained, migrated, or offloaded."""
        resident = [
            req_id for req_id, st in self.blocks.items()
            if st.rank == rank and st.status in ("PREFILLED", "DECODING", "MIGRATING")
        ]
        if resident:
            raise ProvenanceError(
                f"Rank {rank} attempted role switch with live resident KV blocks: {resident[:5]}"
            )
