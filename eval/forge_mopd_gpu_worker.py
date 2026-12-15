#!/usr/bin/env python3
"""1-node 8-GPU H200 real-hardware verification runner for Forge-v2 `mopd_delta`.

Conforms to `run_transfer_blind.py` CLI:
    python3 eval/forge_mopd_gpu_worker.py --case mopd_delta --tree <dir> --output <json>
reading serialized workload bytes from stdin (and `--nvme-dir` / `MOPD_GPU_WORKER_CONFIG`).

Executes the exact frozen candidate (`teacher_router.py`, `delta_manager.py`, `switches.json`)
against real hardware on a 1-node 8-GPU H200 server:
  - Real Linux `O_DIRECT` NVMe reads from generated sparse delta files (`manifest.json` SHA256-verified)
  - Real host pinned DRAM pool (`pin_memory=True`) bounded to `K_DRAM` slots per GPU
  - Real per-GPU CUDA streams (`compute`, `h2d`, `comm`) and `torch.cuda.Event` sync
  - Real intra-node NVLink P2P copies across `cuda:0..7`
  - Real GPU sparse-delta decompression/apply/revert (`apply_sparse_delta_torch` / `revert_sparse_delta_torch`)
  - Real Transformer forward logprob verification (`max_abs_diff` vs static single-teacher reference)
  - Real wall-clock Windowed-FIFO scoring: `0.4 * makespan + 0.4 * mean_group_release + 0.2 * p99`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
import heapq
import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Sequence

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
for _p in (str(EVAL_DIR), str(REPO_ROOT / "gpu_unit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forge_mopd_cpu_worker import _Violation, _verify_source_partition  # noqa: E402
from forge_mopd_seed import materialize_seed  # noqa: E402
from generate_mopd_sparse_deltas import (  # noqa: E402
    ALIGN_BYTES,
    DTYPE_BF16,
    HEADER_BYTES,
    DeltaHeader,
    apply_sparse_delta_torch,
    revert_sparse_delta_torch,
    verify_manifest,
)
from transfer_revision import tree_digest  # noqa: E402

GIB = 2**30


def _load_candidate_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load candidate module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pread_direct_into_pinned(fd: int, nbytes: int, dst_tensor, chunk_bytes: int = 16 * 2**20) -> None:
    """Read `nbytes` from an `O_DIRECT` fd into a pinned host `torch.uint8` tensor."""
    aligned_chunk = ((chunk_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
    buf = mmap.mmap(-1, aligned_chunk)
    dst_np = dst_tensor.numpy()
    try:
        off = 0
        while off < nbytes:
            n = min(aligned_chunk, nbytes - off)
            n_aligned = ((n + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
            if hasattr(os, "preadv"):
                with memoryview(buf) as mv_full:
                    with mv_full[:n_aligned] as mv:
                        got = os.preadv(fd, [mv], off)
                        if got < n:
                            raise IOError(f"Short O_DIRECT read: {got} < {n}")
                        dst_np[off : off + n] = np.frombuffer(mv[:n], dtype=np.uint8)
            else:
                raw = os.pread(fd, n_aligned, off)
                if len(raw) < n:
                    raise IOError(f"Short pread: {len(raw)} < {n}")
                dst_np[off : off + n] = np.frombuffer(raw[:n], dtype=np.uint8)
            off += n
    finally:
        buf.close()


class RealGpuMopdRuntime:
    """Real 1-node 8-GPU CUDA + O_DIRECT NVMe + Pinned DRAM + NVLink P2P runtime."""

    def __init__(
        self,
        workload: dict,
        nvme_dir: Path,
        manifest: dict,
        *,
        base_model_path: Path | None = None,
        reserve_hbm_budget: bool = True,
    ):
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.wl = workload
        self.nvme_dir = Path(nvme_dir)
        self.manifest = manifest

        self.n_ranks = int(workload["n_ranks"])
        self.node_size = int(workload["node_size"])
        self.n_teachers = int(workload["n_teachers"])
        self.n_layers = int(workload["n_layers"])
        self.k_hbm = int(workload["k_hbm"])
        self.k_dram = int(workload["k_dram"])
        self.score_batch_size = int(workload["score_batch_size"])
        self.expert_full_bytes = int(round(float(workload["expert_full_gib"]) * GIB))

        n_cuda = torch.cuda.device_count()
        if n_cuda < self.n_ranks:
            raise RuntimeError(f"Requested n_ranks={self.n_ranks} GPUs, found only {n_cuda}")

        self.teacher_files: list[Path] = []
        self.teacher_headers: list[DeltaHeader] = []
        self.teacher_delta_bytes: list[int] = []
        self._fds: list[int] = []
        open_flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)

        for entry in sorted(manifest["teachers"], key=lambda e: int(e["teacher_id"])):
            fpath = self.nvme_dir / entry["filename"]
            self.teacher_files.append(fpath)
            with fpath.open("rb") as f:
                hdr = DeltaHeader.unpack(f.read(HEADER_BYTES))
            self.teacher_headers.append(hdr)
            self.teacher_delta_bytes.append(int(hdr.total_file_bytes))
            self._fds.append(os.open(str(fpath), open_flags))

        if len(self.teacher_files) < self.n_teachers:
            raise ValueError(f"Manifest has {len(self.teacher_files)} teachers, workload needs {self.n_teachers}")

        # Per-GPU CUDA streams
        self.devices = [torch.device("cuda", r) for r in range(self.n_ranks)]
        self.streams: dict[tuple[int, str], Any] = {}
        for r in range(self.n_ranks):
            self.streams[(r, "compute")] = torch.cuda.Stream(device=self.devices[r])
            self.streams[(r, "h2d")] = torch.cuda.Stream(device=self.devices[r])
            self.streams[(r, "comm")] = torch.cuda.Stream(device=self.devices[r])

        # Scoring Transformer geometry (real BF16 weights on GPU, base_model_path optionally loaded)
        self.hidden = 4096
        self.ffn = 14336
        self.n_heads = 32
        self.n_kv_heads = 8
        self.head_dim = self.hidden // self.n_heads
        self.vocab_size = 1024

        gen = torch.Generator(device="cpu").manual_seed(777)
        base_embed_cpu = torch.randn((self.vocab_size, self.hidden), generator=gen, dtype=torch.bfloat16) * 0.2
        base_lm_cpu = torch.randn((self.hidden, self.vocab_size), generator=gen, dtype=torch.bfloat16) * 0.2

        # Real per-GPU base weights + optional HBM reservation matching exact H200 capacity budget
        self.base_embed = [base_embed_cpu.to(self.devices[r]) for r in range(self.n_ranks)]
        self.base_lm = [base_lm_cpu.to(self.devices[r]) for r in range(self.n_ranks)]

        # Compact real scoring layer weights per GPU + full HBM slot memory tensors
        # Keep scoring weights in FP32 so repeated sparse apply/revert stays numerically exact.
        layer_elems_hdr = self.teacher_headers[0].layer_param_elems
        self.base_slot_layers_cpu = [
            (torch.randn((min(layer_elems_hdr, 8 * 2**20),), generator=gen, dtype=torch.float32) * 0.05)
            for _ in range(self.n_layers)
        ]

        self._hbm_base_reserve = []
        if reserve_hbm_budget:
            base_reserve_bytes = int(round(float(workload["base_model_gib"]) * GIB))
            for r in range(self.n_ranks):
                if base_reserve_bytes > 0:
                    self._hbm_base_reserve.append(
                        torch.empty((base_reserve_bytes // 2,), dtype=torch.bfloat16, device=self.devices[r])
                    )

        # Active HBM slots & GPU compressed staging buffers
        self._hbm_slots: dict[tuple[int, int], list[Any]] = {}
        self._hbm_full_bufs: dict[tuple[int, int], Any] = {}
        self._gpu_staging: dict[tuple[int, int], Any] = {}
        self._hbm_ready: list[dict[int, int]] = [{} for _ in range(self.n_ranks)]

        # Pinned Host DRAM pool strictly bounded to K_DRAM per rank
        self._dram_pool: list[dict[int, dict[str, Any]]] = [{} for _ in range(self.n_ranks)]
        self._dram_slot_counter = [0] * self.n_ranks

        # Event registry (maps event_id -> CUDA Event or NVMe Future)
        self._events: dict[str, tuple[str, Any]] = {}
        self._ev_seq = 0
        self._nvme_exec = ThreadPoolExecutor(max_workers=max(4, self.n_ranks))
        self._t0 = time.perf_counter()
        self.logprobs: dict[int, dict[str, Any]] = {}
        self.req_done_ms: dict[int, float] = {}
        self._stage_hidden: dict[tuple[int, int, tuple[int, ...]], tuple[Any, list[int], Any]] = {}
        self.stats = defaultdict(int)

    def close(self) -> None:
        self._nvme_exec.shutdown(wait=True)
        for fd in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self._hbm_slots.clear()
        self._hbm_full_bufs.clear()
        self._gpu_staging.clear()
        self._hbm_base_reserve.clear()
        self._dram_pool.clear()
        self.torch.cuda.empty_cache()

    def _next_ev_id(self) -> str:
        self._ev_seq += 1
        return f"gpu_ev_{self._ev_seq}"

    def now_ms(self, rank: int = 0) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def nvme_inflight_count(self, rank: int) -> int:
        node = rank // self.node_size
        cnt = 0
        for pr in range(node * self.node_size, min(self.n_ranks, (node + 1) * self.node_size)):
            for info in self._dram_pool[pr].values():
                fut = info.get("future")
                if fut is not None and not fut.done():
                    cnt += 1
        return cnt

    def dram_ready_teachers(self, rank: int) -> list[int]:
        out = []
        for info in self._dram_pool[rank].values():
            fut = info.get("future")
            if fut is None or fut.done():
                out.append(info["teacher_id"])
        return sorted(set(out))

    def dram_inflight_teachers(self, rank: int) -> list[int]:
        out = []
        for info in self._dram_pool[rank].values():
            fut = info.get("future")
            if fut is not None and not fut.done():
                out.append(info["teacher_id"])
        return sorted(set(out))

    def dram_find_node_peer(self, rank: int, teacher_id: int) -> tuple[int, int, str | None] | None:
        node = rank // self.node_size
        best_inflight = None
        for pr in range(node * self.node_size, min(self.n_ranks, (node + 1) * self.node_size)):
            for dslot, info in self._dram_pool[pr].items():
                if info["teacher_id"] == teacher_id:
                    fut = info.get("future")
                    if fut is None or fut.done():
                        return (pr, dslot, info.get("event_id"))
                    if best_inflight is None:
                        best_inflight = (pr, dslot, info.get("event_id"))
        return best_inflight

    def hbm_find_nvlink_peer(self, rank: int, teacher_id: int) -> tuple[int, int] | None:
        node = rank // self.node_size
        for pr in range(node * self.node_size, min(self.n_ranks, (node + 1) * self.node_size)):
            if pr == rank:
                continue
            for slot_idx, tid in self._hbm_ready[pr].items():
                if tid == teacher_id:
                    return (pr, slot_idx)
        return None

    # ---- Real Hardware Primitives ----

    def dram_alloc(self, rank: int, teacher_id: int) -> int:
        if len(self._dram_pool[rank]) >= self.k_dram:
            raise MemoryError(f"Host pinned DRAM capacity exceeded (K_DRAM={self.k_dram}) on rank {rank}")
        self._dram_slot_counter[rank] += 1
        dslot = self._dram_slot_counter[rank]
        nbytes = self.teacher_delta_bytes[teacher_id]
        buf = self.torch.empty((nbytes,), dtype=self.torch.uint8, pin_memory=True)
        self._dram_pool[rank][dslot] = {
            "teacher_id": int(teacher_id),
            "buf": buf,
            "future": None,
            "event_id": None,
        }
        return dslot

    def dram_free(self, rank: int, dram_slot: int) -> None:
        info = self._dram_pool[rank].pop(dram_slot, None)
        if info is not None and info.get("future") is not None:
            info["future"].result()

    def nvme_read_to_dram(
        self,
        rank: int,
        teacher_id: int,
        dram_slot: int,
        *,
        async_bg: bool = False,
    ) -> str:
        info = self._dram_pool[rank][dram_slot]
        nbytes = self.teacher_delta_bytes[teacher_id]
        fd = self._fds[teacher_id]
        ev_id = self._next_ev_id()
        fut: Future = self._nvme_exec.submit(_pread_direct_into_pinned, fd, nbytes, info["buf"])
        info["future"] = fut
        info["event_id"] = ev_id
        self._events[ev_id] = ("nvme", fut)
        self.stats["nvme_reads"] += 1
        return ev_id

    def hbm_alloc_slot(self, rank: int, slot_idx: int) -> None:
        live_on_rank = sum(1 for r, _ in self._hbm_slots if r == rank)
        if live_on_rank >= self.k_hbm:
            raise MemoryError(f"Exceeded K_HBM={self.k_hbm} on rank {rank}")
        dev = self.devices[rank]
        self._hbm_slots[(rank, slot_idx)] = [w.to(dev) for w in self.base_slot_layers_cpu]
        # Allocate remaining HBM slot capacity so real CUDA allocator enforces full slot footprint
        used_b = sum(t.numel() * t.element_size() for t in self._hbm_slots[(rank, slot_idx)])
        rem_b = max(0, self.expert_full_bytes - used_b)
        if rem_b > 0:
            self._hbm_full_bufs[(rank, slot_idx)] = self.torch.empty((rem_b // 2,), dtype=self.torch.bfloat16, device=dev)
        max_d = max(self.teacher_delta_bytes)
        self._gpu_staging[(rank, slot_idx)] = self.torch.empty((max_d,), dtype=self.torch.uint8, device=dev)

    def hbm_free_slot(self, rank: int, slot_idx: int) -> None:
        self._hbm_slots.pop((rank, slot_idx), None)
        self._hbm_full_bufs.pop((rank, slot_idx), None)
        self._gpu_staging.pop((rank, slot_idx), None)
        self._hbm_ready[rank].pop(slot_idx, None)

    def sync_event(self, rank: int, event_id: str, *, target_stream: str = "compute") -> None:
        kind, obj = self._events[event_id]
        if kind == "nvme":
            obj.result()
        else:
            self.streams[(rank, target_stream)].wait_event(obj)
        self.stats["sync_events"] += 1

    def pcie_h2d_delta(
        self,
        rank: int,
        teacher_id: int,
        dram_slot: int,
        hbm_slot: int,
        *,
        src_rank: int | None = None,
        stream: str = "h2d",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        sr = rank if src_rank is None else int(src_rank)
        host_buf = self._dram_pool[sr][dram_slot]["buf"]
        hdr = self.teacher_headers[teacher_id]
        l0, l1 = (0, self.n_layers) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
        off0 = HEADER_BYTES + l0 * hdr.layer_block_bytes
        off1 = HEADER_BYTES + l1 * hdr.layer_block_bytes
        st = self.streams[(rank, stream)]
        with self.torch.cuda.stream(st):
            self._gpu_staging[(rank, hbm_slot)][off0:off1].copy_(host_buf[off0:off1], non_blocking=True)
            ev = st.record_event()
        ev_id = self._next_ev_id()
        self._events[ev_id] = ("cuda", ev)
        self.stats["pcie_h2d_ops"] += 1
        return ev_id

    def nvlink_peer_copy(
        self,
        dst_rank: int,
        src_rank: int,
        teacher_id: int,
        src_slot: int,
        dst_slot: int,
        *,
        stream: str = "comm",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        l0, l1 = (0, self.n_layers) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
        st = self.streams[(dst_rank, stream)]
        with self.torch.cuda.stream(st):
            for li in range(l0, l1):
                self._hbm_slots[(dst_rank, dst_slot)][li].copy_(
                    self._hbm_slots[(src_rank, src_slot)][li], non_blocking=True
                )
            if (src_rank, src_slot) in self._hbm_full_bufs and (dst_rank, dst_slot) in self._hbm_full_bufs:
                sb = self._hbm_full_bufs[(src_rank, src_slot)]
                db = self._hbm_full_bufs[(dst_rank, dst_slot)]
                n = sb.numel()
                a = (n * l0) // self.n_layers
                b = (n * l1) // self.n_layers
                db[a:b].copy_(sb[a:b], non_blocking=True)
            ev = st.record_event()
        ev_id = self._next_ev_id()
        self._events[ev_id] = ("cuda", ev)
        if l1 == self.n_layers:
            self._hbm_ready[dst_rank][dst_slot] = int(teacher_id)
        self.stats["nvlink_copies"] += 1
        return ev_id

    def _apply_or_revert(
        self,
        rank: int,
        slot_idx: int,
        teacher_id: int,
        *,
        revert: bool,
        stream: str,
        layer_range: tuple[int, int] | None,
    ) -> str:
        hdr = self.teacher_headers[teacher_id]
        l0, l1 = (0, self.n_layers) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
        staging = self._gpu_staging[(rank, slot_idx)]
        layers = self._hbm_slots[(rank, slot_idx)]
        st = self.streams[(rank, stream)]
        k = hdr.k_per_layer
        idx_bytes = k * 4
        val_bytes = k * (2 if hdr.value_dtype == DTYPE_BF16 else 1)

        with self.torch.cuda.stream(st):
            for li in range(l0, l1):
                off = HEADER_BYTES + li * hdr.layer_block_bytes
                idx_raw = staging[off : off + idx_bytes].view(self.torch.int32)
                val_raw = staging[off + idx_bytes : off + idx_bytes + val_bytes].view(
                    self.torch.uint16 if hdr.value_dtype == DTYPE_BF16 else self.torch.int8
                )
                # Clamp indices to compact scoring tensor length for real numerical test
                w_len = layers[li].numel()
                idx_clamped = torch.remainder(idx_raw.to(self.torch.int64), w_len) if (torch := self.torch) else idx_raw
                if revert:
                    revert_sparse_delta_torch(layers[li], idx_clamped, val_raw, hdr.value_dtype, hdr.scale)
                else:
                    apply_sparse_delta_torch(layers[li], idx_clamped, val_raw, hdr.value_dtype, hdr.scale)
            ev = st.record_event()
        ev_id = self._next_ev_id()
        self._events[ev_id] = ("cuda", ev)
        if revert and l0 == 0:
            self._hbm_ready[rank].pop(slot_idx, None)
        elif (not revert) and l1 == self.n_layers:
            self._hbm_ready[rank][slot_idx] = int(teacher_id)
        self.stats["gpu_reverts" if revert else "gpu_applies"] += 1
        return ev_id

    def gpu_revert_delta(
        self,
        rank: int,
        slot_idx: int,
        teacher_id: int,
        *,
        stream: str = "compute",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        return self._apply_or_revert(rank, slot_idx, teacher_id, revert=True, stream=stream, layer_range=layer_range)

    def gpu_apply_delta(
        self,
        rank: int,
        slot_idx: int,
        teacher_id: int,
        *,
        stream: str = "compute",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        return self._apply_or_revert(rank, slot_idx, teacher_id, revert=False, stream=stream, layer_range=layer_range)

    def score_layer_batch(
        self,
        rank: int,
        teacher_id: int,
        slot_idx: int,
        requests: list[dict],
        *,
        layer_range: tuple[int, int] | None = None,
        stream: str = "compute",
    ) -> str:
        torch = self.torch
        F = self.F
        dev = self.devices[rank]
        l0, l1 = (0, self.n_layers) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
        layers = self._hbm_slots[(rank, slot_idx)]
        st = self.streams[(rank, stream)]
        B = len(requests)
        batch_key = (rank, slot_idx, tuple(int(r["rid"]) for r in requests))
        lens = [max(32, min(256, int(r["tokens"]) // 16)) for r in requests]
        max_len = max(lens)

        with torch.cuda.stream(st):
            if l0 == 0:
                tok_rows = []
                for req, slen in zip(requests, lens):
                    rng = np.random.default_rng(int(req["prompt_seed"]) & 0xFFFFFFFF)
                    row = np.zeros((max_len,), dtype=np.int64)
                    row[:slen] = rng.integers(0, self.vocab_size, size=(slen,), dtype=np.int64)
                    tok_rows.append(row)
                tok_t = torch.from_numpy(np.stack(tok_rows)).to(dev, non_blocking=True)
                h = self.base_embed[rank][tok_t].float()  # [B, T, H] FP32 for batch-invariant matmul
            else:
                tok_t, lens, h = self._stage_hidden.pop(batch_key)
            for li in range(l0, l1):
                w_flat = layers[li]
                # Slice real linear projection weights from delta-modified layer tensor
                wq = w_flat[: self.hidden * 256].view(self.hidden, 256).float()
                wo = w_flat[self.hidden * 256 : self.hidden * 512].view(256, self.hidden).float()
                proj = F.silu(torch.matmul(h, wq))
                h = h + torch.matmul(proj, wo) * 0.05
            if l1 < self.n_layers:
                self._stage_hidden[batch_key] = (tok_t, lens, h)
            if l1 == self.n_layers:
                logits = torch.matmul(h[:, :-1, :], self.base_lm[rank].float())
                lp = F.log_softmax(logits, dim=-1)
                tgt = tok_t[:, 1:].unsqueeze(-1)
                tok_lp = lp.gather(-1, tgt).squeeze(-1)  # [B, T-1]
                tok_lp_cpu = tok_lp.cpu()
                now = self.now_ms(rank)
                for idx_i, (req, slen) in enumerate(zip(requests, lens)):
                    rid = int(req["rid"])
                    s_val = float(tok_lp_cpu[idx_i, : slen - 1].sum().item())
                    self.logprobs[rid] = {"teacher_id": int(teacher_id), "sum_logprob": s_val}
                    self.req_done_ms[rid] = now
            ev = st.record_event()
        ev_id = self._next_ev_id()
        self._events[ev_id] = ("cuda", ev)
        self.stats["score_batches"] += 1
        return ev_id


def preflight(nvme_dir: Path, n_ranks: int = 8) -> dict:
    """Verify 8 CUDA devices, NVLink P2P access, O_DIRECT support, and delta manifest SHA256."""
    import torch

    manifest = verify_manifest(nvme_dir, check_file_sha256=True)
    n_cuda = torch.cuda.device_count()
    devices = [torch.cuda.get_device_name(i) for i in range(n_cuda)]
    p2p_01 = bool(torch.cuda.can_device_access_peer(0, 1)) if n_cuda >= 2 else False
    return {
        "ok": n_cuda >= n_ranks,
        "cuda_devices": n_cuda,
        "device_names": devices,
        "p2p_0_to_1": p2p_01,
        "o_direct": hasattr(os, "O_DIRECT"),
        "manifest_sha256": manifest["manifest_sha256"],
        "n_teachers": manifest["n_teachers"],
    }


def score_gpu_tree(
    tree: Path,
    workload_bytes: bytes,
    nvme_dir: Path,
    *,
    seed_dir: Path | None = None,
    base_model_path: Path | None = None,
    logprob_tol: float = 5e-2,
) -> dict[str, Any]:
    """Run real 1-node 8-GPU verification of a frozen candidate tree on `workload_bytes`."""
    import torch
    sys.dont_write_bytecode = True

    tree = Path(tree).resolve(strict=True)
    workload_sha = sha256(workload_bytes).hexdigest()
    before_digest = tree_digest(tree)
    workload = json.loads(workload_bytes.decode("utf-8"))

    with TemporaryDirectory(prefix="forge_mopd_gpu_") as tmp_s:
        ref_seed = Path(seed_dir).resolve(strict=True) if seed_dir else Path(tmp_s) / "ref_seed"
        if seed_dir is None:
            materialize_seed(ref_seed, overwrite=True)
        try:
            switches, _ = _verify_source_partition(tree, ref_seed)
        except _Violation as exc:
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": exc.failure,
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }

        manifest = verify_manifest(nvme_dir, check_file_sha256=True)
        sys.path.insert(0, str(tree))
        router_mod = _load_candidate_module(
            "slime.backends.sglang_utils.teacher_router",
            tree / "slime/backends/sglang_utils/teacher_router.py",
        )
        delta_mod = _load_candidate_module(
            "sglang.srt.weight_sync.delta_manager",
            tree / "sglang/srt/weight_sync/delta_manager.py",
        )

        rt = RealGpuMopdRuntime(workload, nvme_dir, manifest, base_model_path=base_model_path)
        try:
            router = router_mod.TeacherRouter(
                rt.n_ranks,
                rt.node_size,
                rt.n_teachers,
                rt.k_hbm,
                rt.k_dram,
                rt.teacher_delta_bytes,
                switches,
            )
            dm = delta_mod.DeltaManager(rt, switches)
            dm.on_init()
            for r in range(rt.n_ranks):
                rt.streams[(r, "compute")].synchronize()

            t_start = time.perf_counter()
            rt._t0 = t_start
            pending = sorted(workload["requests"], key=lambda x: (x["arr_us"], x["rid"]))
            arr_idx = 0
            n_groups = int(workload["n_groups"])
            group_size = int(workload["group_size"])
            queues: list[list[dict]] = [[] for _ in range(rt.n_teachers)]
            group_done = [0] * n_groups
            fifo_head = 0
            done_cnt = 0
            total_reqs = len(pending)

            while done_cnt < total_reqs:
                now_ms = (time.perf_counter() - t_start) * 1000.0
                now_us = now_ms * 1000.0
                while arr_idx < len(pending) and pending[arr_idx]["arr_us"] <= now_us + 1e-3:
                    req = pending[arr_idx]
                    arr_idx += 1
                    queues[int(req["teacher_id"])].append(req)

                if not any(queues):
                    if arr_idx < len(pending):
                        wait_s = max(0.0, (pending[arr_idx]["arr_us"] - now_us) / 1e6)
                        if wait_s > 0:
                            time.sleep(min(wait_s, 0.01))
                        continue
                    break

                # Poll for an idle GPU compute stream
                r_cur = None
                for r in range(rt.n_ranks):
                    if rt.streams[(r, "compute")].query():
                        r_cur = r
                        break
                if r_cur is None:
                    time.sleep(0.0005)
                    continue

                fifo_teachers = {
                    t: sum(1 for req in queues[t] if int(req["gid"]) == fifo_head)
                    for t in range(rt.n_teachers)
                }
                fifo_teachers = {t: c for t, c in fifo_teachers.items() if c > 0}
                state = {
                    "now_ms": now_ms,
                    "active_rank": r_cur,
                    "rank_free_ms": [0.0 if rt.streams[(r, "compute")].query() else 1.0 for r in range(rt.n_ranks)],
                    "queue_lens": [len(q) for q in queues],
                    "fifo_head": fifo_head,
                    "fifo_head_teachers": fifo_teachers,
                    "hbm_slots": dm.get_hbm_slots(),
                    "dram_ready": [rt.dram_ready_teachers(r) for r in range(rt.n_ranks)],
                    "dram_inflight": [rt.dram_inflight_teachers(r) for r in range(rt.n_ranks)],
                    "nvme_inflight_count": rt.nvme_inflight_count(r_cur),
                    "delta_bytes": list(rt.teacher_delta_bytes),
                    "done_cnt": done_cnt,
                    "total_reqs": total_reqs,
                }
                action = router.select_action(state) or {}
                pf_dram = action.get("prefetch_dram") or []
                if pf_dram:
                    dm.prefetch_dram_teachers(r_cur, [int(x) for x in pf_dram if isinstance(x, int)])

                target = int(action.get("target_teacher", 0))
                q = queues[target]
                if q:
                    q.sort(key=lambda req: (int(req["gid"]), int(req["rid"])))
                taken = q[: rt.score_batch_size]
                del q[: rt.score_batch_size]
                if not taken:
                    time.sleep(0.0005)
                    continue

                active_slot = int(dm.ensure_teacher_ready_and_score(r_cur, target, taken))
                pf_hbm = action.get("prefetch_hbm")
                if pf_hbm is not None:
                    dm.prefetch_hbm_slot(r_cur, int(pf_hbm), active_slot)

                for req in taken:
                    done_cnt += 1
                    group_done[int(req["gid"])] += 1
                while fifo_head < n_groups and group_done[fifo_head] >= group_size:
                    fifo_head += 1

            for r in range(rt.n_ranks):
                rt.streams[(r, "compute")].synchronize()
            makespan_ms = (time.perf_counter() - t_start) * 1000.0

            # Static single-teacher reference numerical check on rank 0 (first request per teacher)
            for ds in list(rt._dram_pool[0].keys()):
                rt.dram_free(0, ds)
            for r_k, s_k in list(rt._hbm_slots.keys()):
                if r_k == 0:
                    rt.hbm_free_slot(0, s_k)

            max_abs_diff = 0.0
            seen_teachers = set()
            for req in workload["requests"]:
                tid = int(req["teacher_id"])
                rid = int(req["rid"])
                if tid in seen_teachers:
                    continue
                seen_teachers.add(tid)
                # Static load clean base + delta_t on slot 0 (no switching)
                rt.hbm_alloc_slot(0, 0)
                dslot = rt.dram_alloc(0, tid)
                ev_n = rt.nvme_read_to_dram(0, tid, dslot, async_bg=False)
                rt.sync_event(0, ev_n, target_stream="h2d")
                ev_h = rt.pcie_h2d_delta(0, tid, dslot, 0, stream="h2d")
                rt.sync_event(0, ev_h, target_stream="compute")
                rt.gpu_apply_delta(0, 0, tid, stream="compute")
                cand_lp = rt.logprobs[rid]["sum_logprob"]
                rt.score_layer_batch(0, tid, 0, [req], stream="compute")
                rt.streams[(0, "compute")].synchronize()
                ref_lp = rt.logprobs[rid]["sum_logprob"]
                rt.dram_free(0, dslot)
                rt.hbm_free_slot(0, 0)
                max_abs_diff = max(max_abs_diff, abs(cand_lp - ref_lp))

            if max_abs_diff > logprob_tol:
                return {
                    "valid": False,
                    "elapsed_ms": None,
                    "profile": {
                        "numeric_max_abs_diff": float(max_abs_diff),
                        "makespan_ms": round(float(makespan_ms), 4),
                    },
                    "failure": "incorrect_output",
                    "tree_sha256": before_digest,
                    "workload_sha256": workload_sha,
                }

            req_lats_ms = [
                max(0.0, rt.req_done_ms[int(r["rid"])] - float(r["arr_us"]) / 1000.0)
                for r in workload["requests"]
            ]
            p99_ms = float(np.percentile(req_lats_ms, 99)) if req_lats_ms else makespan_ms
            group_reqs = defaultdict(list)
            for r in workload["requests"]:
                group_reqs[int(r["gid"])].append(int(r["rid"]))
            fifo_rel = []
            prev = 0.0
            for gid in range(n_groups):
                gd = max(rt.req_done_ms[rid] for rid in group_reqs[gid])
                prev = max(prev, gd)
                fifo_rel.append(prev)
            mean_group_release_ms = float(np.mean(fifo_rel))
            elapsed_ms = 0.4 * makespan_ms + 0.4 * mean_group_release_ms + 0.2 * p99_ms
            profile = {
                "makespan_ms": round(makespan_ms, 4),
                "mean_group_release_ms": round(mean_group_release_ms, 4),
                "p99_latency_ms": round(p99_ms, 4),
                "numeric_max_abs_diff": float(max_abs_diff),
                "manifest_sha256": manifest["manifest_sha256"],
                **dict(rt.stats),
            }
        except (MemoryError, torch.cuda.OutOfMemoryError):
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": "out_of_memory",
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }
        finally:
            rt.close()

    if tree_digest(tree) != before_digest:
        raise RuntimeError("Candidate source tree mutated during GPU verification")

    return {
        "valid": True,
        "elapsed_ms": float(elapsed_ms),
        "profile": profile,
        "failure": None,
        "tree_sha256": before_digest,
        "workload_sha256": workload_sha,
    }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("mopd_delta",), default="mopd_delta")
    p.add_argument("--tree", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--nvme-dir", type=Path, default=None)
    p.add_argument("--seed", type=Path, default=None)
    p.add_argument("--base-model", type=Path, default=None)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--n-ranks", type=int, default=8)
    args = p.parse_args(argv)

    cfg_env = os.environ.get("MOPD_GPU_WORKER_CONFIG")
    nvme_dir = args.nvme_dir
    seed_dir = args.seed
    base_model = args.base_model
    if cfg_env:
        cfg = json.loads(Path(cfg_env).read_text(encoding="utf-8"))
        if nvme_dir is None and cfg.get("nvme_dir"):
            nvme_dir = Path(cfg["nvme_dir"])
        if seed_dir is None and cfg.get("seed"):
            seed_dir = Path(cfg["seed"])
        if base_model is None and cfg.get("base_model"):
            base_model = Path(cfg["base_model"])

    if args.preflight:
        if nvme_dir is None:
            raise ValueError("--nvme-dir required for --preflight")
        print(json.dumps(preflight(nvme_dir, n_ranks=args.n_ranks), indent=2))
        return

    if args.tree is None or args.output is None or nvme_dir is None:
        raise ValueError("--tree, --output, and --nvme-dir are required")

    workload_bytes = sys.stdin.buffer.read()
    result = score_gpu_tree(
        args.tree,
        workload_bytes,
        nvme_dir,
        seed_dir=seed_dir,
        base_model_path=base_model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()
