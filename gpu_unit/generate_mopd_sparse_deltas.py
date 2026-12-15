#!/usr/bin/env python3
"""Deterministic sparse delta generator, manifest verifier, and pinned apply/revert operators for Forge-v2 `mopd_delta`.

Generates `E` (default 32) 4096-byte page-aligned compressed sparse delta files on local NVMe
for genuine `O_DIRECT` reading, pinned DRAM staging, PCIe H2D transfer, GPU sparse-delta
decompression/apply/revert, and real logprob numerical verification.

Supports two presets (plus custom overrides):
  - `prod`  : 1-node 8-GPU H200 scale (default 32 teachers, 2.5-3.2 GiB per teacher delta on NVMe,
              aligned to a real open-source base model such as Qwen3.5-35B-A3B or Qwen3-14B/32B).
  - `small` : Fast CPU/unit-test numerical witness scale (2 layers, H=64, FFN=128, vocab=256).

Binary format (`MOPD_DLT` v1, 4096-byte aligned for Linux O_DIRECT):
  [0 .. 4095]   Fixed 4096-byte header (magic, version, geometry, dtype, SHA256 of payload)
  [4096 .. EOF] `n_layers` consecutive 4096-byte-aligned layer blocks, each containing:
                  - `indices`: int32[k_per_layer] strictly increasing unique flat parameter indices
                  - `values` : uint16[k_per_layer] (BF16 bits) or int8[k_per_layer] (FP8/INT8 scaled)
                  - zero padding to 4096-byte boundary
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

MAGIC = b"MOPD_DLT"
FORMAT_VERSION = 1
ALIGN_BYTES = 4096
HEADER_BYTES = 4096
DTYPE_BF16 = 0
DTYPE_FP8_SCALED = 1

# Header struct: <8sIIIIQ IQQQQf32s  -> 8 + 16 + 8 + 4 + 32 + 4 + 32 = 104 bytes (padded to 4096)
_HEADER_FMT = "<8sIIIIQIQQQQf32s"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((int(n) + align - 1) // align) * align


def bf16_bits_to_f32_np(bits: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 BF16 (uint16) -> float32 conversion via bit shift."""
    u32 = bits.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_bits_np(arr: np.ndarray) -> np.ndarray:
    """Deterministic round-to-nearest-even float32 -> BF16 (uint16)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


@dataclass(frozen=True)
class DeltaHeader:
    teacher_id: int
    n_layers: int
    k_per_layer: int
    layer_param_elems: int
    value_dtype: int
    layer_block_bytes: int
    payload_bytes: int
    total_file_bytes: int
    seed: int
    scale: float
    payload_sha256: str

    def pack(self) -> bytes:
        raw = struct.pack(
            _HEADER_FMT,
            MAGIC,
            FORMAT_VERSION,
            self.teacher_id,
            self.n_layers,
            self.k_per_layer,
            self.layer_param_elems,
            self.value_dtype,
            self.layer_block_bytes,
            self.payload_bytes,
            self.total_file_bytes,
            self.seed,
            float(self.scale),
            bytes.fromhex(self.payload_sha256),
        )
        return raw + b"\x00" * (HEADER_BYTES - len(raw))

    @classmethod
    def unpack(cls, buf: bytes) -> "DeltaHeader":
        if len(buf) < _HEADER_SIZE:
            raise ValueError("Truncated sparse delta header")
        (
            magic,
            version,
            teacher_id,
            n_layers,
            k_per_layer,
            layer_param_elems,
            value_dtype,
            layer_block_bytes,
            payload_bytes,
            total_file_bytes,
            seed,
            scale,
            digest_bytes,
        ) = struct.unpack(_HEADER_FMT, buf[:_HEADER_SIZE])
        if magic != MAGIC or version != FORMAT_VERSION:
            raise ValueError(f"Invalid sparse delta header magic={magic!r} version={version}")
        if value_dtype not in (DTYPE_BF16, DTYPE_FP8_SCALED):
            raise ValueError(f"Unsupported value_dtype={value_dtype}")
        return cls(
            teacher_id=int(teacher_id),
            n_layers=int(n_layers),
            k_per_layer=int(k_per_layer),
            layer_param_elems=int(layer_param_elems),
            value_dtype=int(value_dtype),
            layer_block_bytes=int(layer_block_bytes),
            payload_bytes=int(payload_bytes),
            total_file_bytes=int(total_file_bytes),
            seed=int(seed),
            scale=float(scale),
            payload_sha256=digest_bytes.hex(),
        )


@dataclass
class SparseDelta:
    """In-memory representation of a teacher's per-layer compressed sparse delta."""
    header: DeltaHeader
    indices: list[np.ndarray]   # list of int32[k_per_layer]
    values: list[np.ndarray]    # list of uint16[k_per_layer] (BF16) or int8[k_per_layer] (FP8/INT8)


def value_itemsize(value_dtype: int) -> int:
    return 2 if value_dtype == DTYPE_BF16 else 1


def compute_layer_block_bytes(k_per_layer: int, value_dtype: int) -> int:
    raw = int(k_per_layer) * (4 + value_itemsize(value_dtype))
    return align_up(raw, ALIGN_BYTES)


def _generate_layer_arrays(
    rng: np.random.Generator,
    k_per_layer: int,
    layer_param_elems: int,
    value_dtype: int,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate strictly ascending unique int32 indices and quantized sparse delta values."""
    if k_per_layer <= 0 or k_per_layer > layer_param_elems:
        raise ValueError(f"k_per_layer={k_per_layer} out of range for layer_param_elems={layer_param_elems}")
    stride = layer_param_elems // k_per_layer
    base = np.arange(k_per_layer, dtype=np.int64) * stride
    if stride > 1:
        jitter = rng.integers(0, stride, size=k_per_layer, dtype=np.int64)
        idx = (base + jitter).astype(np.int32)
    else:
        idx = base.astype(np.int32)

    # Non-zero structured delta magnitudes so skipping apply or revert causes unmistakable logprob drift.
    raw = rng.normal(0.0, scale, size=k_per_layer).astype(np.float32)
    # Push very small values away from zero so deltas carry meaningful signal.
    signs = np.where(raw >= 0.0, np.float32(1.0), np.float32(-1.0))
    raw = np.where(np.abs(raw) < scale * 0.25, signs * np.float32(scale * 0.5), raw)
    if value_dtype == DTYPE_BF16:
        vals = f32_to_bf16_bits_np(raw)
    else:
        q = np.clip(np.round(raw / max(scale / 32.0, 1e-6)), -127, 127).astype(np.int8)
        q = np.where(q == 0, np.int8(1), q)
        vals = q
    return idx, vals


def _decode_values_f32_np(values: np.ndarray, value_dtype: int, scale: float) -> np.ndarray:
    if value_dtype == DTYPE_BF16:
        return bf16_bits_to_f32_np(values)
    return values.astype(np.float32) * np.float32(max(scale / 32.0, 1e-6))


# ---------------------------------------------------------------------------
# Fixed Pinned Decompression / Apply / Revert Operators (NumPy & PyTorch)
# ---------------------------------------------------------------------------

def apply_sparse_delta_np(
    layer_flat: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    value_dtype: int,
    scale: float,
) -> np.ndarray:
    """Pinned operator: decompress sparse delta and add in-place to flat float32 layer buffer."""
    dv = _decode_values_f32_np(values, value_dtype, scale)
    layer_flat[indices] += dv
    return layer_flat


def revert_sparse_delta_np(
    layer_flat: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    value_dtype: int,
    scale: float,
) -> np.ndarray:
    """Pinned operator: exact inverse subtraction restoring base weights from flat float32 layer buffer."""
    dv = _decode_values_f32_np(values, value_dtype, scale)
    layer_flat[indices] -= dv
    return layer_flat


def apply_sparse_delta_torch(
    layer_tensor,
    indices_t,
    values_t,
    value_dtype: int,
    scale: float,
):
    """Pinned PyTorch GPU operator: decompress sparse delta and apply in-place via index_add_."""
    import torch

    flat = layer_tensor.view(-1)
    idx = indices_t.to(dtype=torch.int64, non_blocking=True)
    if value_dtype == DTYPE_BF16:
        dv = values_t.view(torch.bfloat16).to(dtype=flat.dtype)
    else:
        dv = values_t.to(dtype=flat.dtype) * float(max(scale / 32.0, 1e-6))
    flat.index_add_(0, idx, dv)
    return layer_tensor


def revert_sparse_delta_torch(
    layer_tensor,
    indices_t,
    values_t,
    value_dtype: int,
    scale: float,
):
    """Pinned PyTorch GPU operator: exact inverse revert via index_add_(-dv)."""
    import torch

    flat = layer_tensor.view(-1)
    idx = indices_t.to(dtype=torch.int64, non_blocking=True)
    if value_dtype == DTYPE_BF16:
        dv = values_t.view(torch.bfloat16).to(dtype=flat.dtype)
    else:
        dv = values_t.to(dtype=flat.dtype) * float(max(scale / 32.0, 1e-6))
    flat.index_add_(0, idx, -dv)
    return layer_tensor


def apply_sparse_delta(
    slot_layers: Sequence,
    delta: SparseDelta,
    layer_indices: Sequence[int] | None = None,
) -> None:
    """Apply `delta` to `slot_layers` (NumPy flat arrays or PyTorch tensors) for specified layers."""
    layers = range(delta.header.n_layers) if layer_indices is None else layer_indices
    for li in layers:
        target = slot_layers[li]
        if isinstance(target, np.ndarray):
            apply_sparse_delta_np(
                target,
                delta.indices[li],
                delta.values[li],
                delta.header.value_dtype,
                delta.header.scale,
            )
        else:
            apply_sparse_delta_torch(
                target,
                delta.indices[li],
                delta.values[li],
                delta.header.value_dtype,
                delta.header.scale,
            )


def revert_sparse_delta(
    slot_layers: Sequence,
    delta: SparseDelta,
    layer_indices: Sequence[int] | None = None,
) -> None:
    """Revert `delta` from `slot_layers` (NumPy flat arrays or PyTorch tensors) for specified layers."""
    layers = range(delta.header.n_layers) if layer_indices is None else layer_indices
    for li in layers:
        target = slot_layers[li]
        if isinstance(target, np.ndarray):
            revert_sparse_delta_np(
                target,
                delta.indices[li],
                delta.values[li],
                delta.header.value_dtype,
                delta.header.scale,
            )
        else:
            revert_sparse_delta_torch(
                target,
                delta.indices[li],
                delta.values[li],
                delta.header.value_dtype,
                delta.header.scale,
            )


# ---------------------------------------------------------------------------
# Streaming Page-Aligned NVMe Delta File Writer & Loader
# ---------------------------------------------------------------------------

def write_sparse_delta_file(
    path: Path,
    *,
    teacher_id: int,
    n_layers: int,
    k_per_layer: int,
    layer_param_elems: int,
    value_dtype: int = DTYPE_BF16,
    seed: int = 1000,
    scale: float = 0.08,
    chunk_entries: int = 2_000_000,
) -> dict:
    """Write a single 4096-byte page-aligned sparse delta file with streaming SHA256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    item_sz = value_itemsize(value_dtype)
    layer_block_bytes = compute_layer_block_bytes(k_per_layer, value_dtype)
    payload_bytes = n_layers * layer_block_bytes
    total_file_bytes = HEADER_BYTES + payload_bytes
    raw_layer_bytes = k_per_layer * (4 + item_sz)
    pad_bytes = b"\x00" * (layer_block_bytes - raw_layer_bytes)

    payload_hasher = sha256()
    rng = np.random.default_rng(int(seed) + int(teacher_id) * 10007)

    with path.open("wb") as f:
        # Placeholder 4096-byte header; overwritten after streaming payload SHA256.
        f.write(b"\x00" * HEADER_BYTES)
        stride = layer_param_elems // k_per_layer
        if stride < 1:
            raise ValueError(f"k_per_layer={k_per_layer} exceeds layer_param_elems={layer_param_elems}")

        for _li in range(n_layers):
            # Stream indices first, then values, in bounded RAM chunks.
            layer_rng_seed = int(rng.integers(0, 2**62))
            idx_rng = np.random.default_rng(layer_rng_seed)
            offset = 0
            while offset < k_per_layer:
                cnt = min(chunk_entries, k_per_layer - offset)
                base = (np.arange(offset, offset + cnt, dtype=np.int64)) * stride
                if stride > 1:
                    jitter = idx_rng.integers(0, stride, size=cnt, dtype=np.int64)
                    idx_chunk = (base + jitter).astype(np.int32)
                else:
                    idx_chunk = base.astype(np.int32)
                b = idx_chunk.tobytes()
                f.write(b)
                payload_hasher.update(b)
                offset += cnt

            val_rng = np.random.default_rng(layer_rng_seed + 1)
            offset = 0
            while offset < k_per_layer:
                cnt = min(chunk_entries, k_per_layer - offset)
                raw = val_rng.normal(0.0, scale, size=cnt).astype(np.float32)
                signs = np.where(raw >= 0.0, np.float32(1.0), np.float32(-1.0))
                raw = np.where(np.abs(raw) < scale * 0.25, signs * np.float32(scale * 0.5), raw)
                if value_dtype == DTYPE_BF16:
                    v_chunk = f32_to_bf16_bits_np(raw)
                else:
                    q = np.clip(np.round(raw / max(scale / 32.0, 1e-6)), -127, 127).astype(np.int8)
                    v_chunk = np.where(q == 0, np.int8(1), q)
                b = v_chunk.tobytes()
                f.write(b)
                payload_hasher.update(b)
                offset += cnt

            if pad_bytes:
                f.write(pad_bytes)
                payload_hasher.update(pad_bytes)

        payload_hex = payload_hasher.hexdigest()
        header = DeltaHeader(
            teacher_id=teacher_id,
            n_layers=n_layers,
            k_per_layer=k_per_layer,
            layer_param_elems=layer_param_elems,
            value_dtype=value_dtype,
            layer_block_bytes=layer_block_bytes,
            payload_bytes=payload_bytes,
            total_file_bytes=total_file_bytes,
            seed=int(seed),
            scale=float(scale),
            payload_sha256=payload_hex,
        )
        hdr_bytes = header.pack()
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()

    file_hasher = sha256()
    file_hasher.update(hdr_bytes)
    # Re-hash payload via buffered read only for small files, or combine header+payload digest?
    # Compute true whole-file SHA256 accurately in streaming 8 MiB chunks.
    file_hasher = sha256()
    with path.open("rb") as rf:
        while blk := rf.read(8 * 2**20):
            file_hasher.update(blk)
    file_sha = file_hasher.hexdigest()
    return {
        "teacher_id": teacher_id,
        "filename": path.name,
        "n_layers": n_layers,
        "k_per_layer": k_per_layer,
        "layer_param_elems": layer_param_elems,
        "value_dtype": value_dtype,
        "layer_block_bytes": layer_block_bytes,
        "payload_bytes": payload_bytes,
        "total_file_bytes": total_file_bytes,
        "scale": float(scale),
        "payload_sha256": payload_hex,
        "file_sha256": file_sha,
    }


def load_sparse_delta_file(path: Path, *, verify_sha256: bool = True) -> SparseDelta:
    """Load a page-aligned sparse delta file into memory (for small/medium models or per-teacher testing)."""
    data = Path(path).read_bytes()
    header = DeltaHeader.unpack(data[:HEADER_BYTES])
    if len(data) != header.total_file_bytes:
        raise ValueError(f"Size mismatch for {path}: got {len(data)}, expected {header.total_file_bytes}")
    payload = memoryview(data)[HEADER_BYTES:]
    if verify_sha256:
        got = sha256(payload).hexdigest()
        if got != header.payload_sha256:
            raise ValueError(f"Payload SHA256 mismatch for {path}: got {got}, expected {header.payload_sha256}")

    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    k = header.k_per_layer
    idx_bytes = k * 4
    val_dt = np.uint16 if header.value_dtype == DTYPE_BF16 else np.int8
    val_bytes = k * value_itemsize(header.value_dtype)
    for li in range(header.n_layers):
        off = li * header.layer_block_bytes
        idx_arr = np.frombuffer(payload[off : off + idx_bytes], dtype=np.int32).copy()
        val_arr = np.frombuffer(payload[off + idx_bytes : off + idx_bytes + val_bytes], dtype=val_dt).copy()
        indices.append(idx_arr)
        values.append(val_arr)
    return SparseDelta(header=header, indices=indices, values=values)


def generate_delta_set(
    out_dir: Path,
    *,
    preset: str = "prod",
    n_teachers: int = 32,
    n_layers: int | None = None,
    min_delta_gib: float = 2.5,
    max_delta_gib: float = 3.2,
    layer_param_elems: int | None = None,
    sparse_ratio: float | None = None,
    value_dtype: int = DTYPE_BF16,
    seed: int = 2026,
    base_model_name: str = "Qwen3.5-35B-A3B",
) -> dict:
    """Generate `n_teachers` deterministic sparse delta files and write `manifest.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if preset == "small":
        spec = SmallTransformerSpec()
        nl = n_layers if n_layers is not None else spec.n_layers
        lpe = layer_param_elems if layer_param_elems is not None else spec.layer_param_elems
        ratio_lo, ratio_hi = (sparse_ratio, sparse_ratio) if sparse_ratio is not None else (0.08, 0.14)
        scale = 0.12
    elif preset == "prod":
        nl = n_layers if n_layers is not None else 24
        # Default 16 GiB full expert weights in BF16 = 8B elems across 24 layers (~357M elems/layer)
        lpe = layer_param_elems if layer_param_elems is not None else (16 * 2**30 // 2) // nl
        ratio_lo = ratio_hi = sparse_ratio if sparse_ratio is not None else 0.0
        scale = 0.04
    else:
        raise ValueError(f"Unknown preset: {preset}")

    item_sz = value_itemsize(value_dtype)
    entries = []
    for t in range(n_teachers):
        if preset == "prod" and sparse_ratio is None:
            target_gib = float(rng.uniform(min_delta_gib, max_delta_gib))
            target_bytes = int(target_gib * (2**30))
            k_per_layer = max(1024, (target_bytes // nl) // (4 + item_sz))
            k_per_layer = min(k_per_layer, lpe)
        else:
            r = float(rng.uniform(ratio_lo, ratio_hi))
            k_per_layer = max(64, min(lpe, int(lpe * r)))
        fpath = out_dir / f"teacher_{t:03d}.mopd"
        info = write_sparse_delta_file(
            fpath,
            teacher_id=t,
            n_layers=nl,
            k_per_layer=k_per_layer,
            layer_param_elems=lpe,
            value_dtype=value_dtype,
            seed=seed,
            scale=scale,
        )
        entries.append(info)

    manifest = {
        "schema": "forge_mopd_delta_manifest_v1",
        "preset": preset,
        "base_model_name": base_model_name,
        "seed": int(seed),
        "n_teachers": int(n_teachers),
        "n_layers": int(nl),
        "layer_param_elems": int(lpe),
        "value_dtype": int(value_dtype),
        "align_bytes": ALIGN_BYTES,
        "teachers": entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest["manifest_sha256"] = sha256(manifest_bytes).hexdigest()
    return manifest


def verify_manifest(delta_dir: Path, *, check_file_sha256: bool = True) -> dict:
    """Verify every teacher delta file listed in `delta_dir/manifest.json`."""
    delta_dir = Path(delta_dir)
    manifest_path = delta_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema") != "forge_mopd_delta_manifest_v1":
        raise ValueError("Unexpected delta manifest schema")
    for entry in manifest["teachers"]:
        fpath = delta_dir / entry["filename"]
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing teacher delta file: {fpath}")
        if fpath.stat().st_size != entry["total_file_bytes"]:
            raise ValueError(f"File size mismatch for {fpath}")
        with fpath.open("rb") as f:
            hdr = DeltaHeader.unpack(f.read(HEADER_BYTES))
        if hdr.teacher_id != entry["teacher_id"] or hdr.payload_sha256 != entry["payload_sha256"]:
            raise ValueError(f"Header mismatch for {fpath}")
        if check_file_sha256:
            h = sha256()
            with fpath.open("rb") as f:
                while blk := f.read(8 * 2**20):
                    h.update(blk)
            if h.hexdigest() != entry["file_sha256"]:
                raise ValueError(f"File SHA256 mismatch for {fpath}")
    manifest["manifest_sha256"] = sha256(manifest_bytes).hexdigest()
    return manifest


# ---------------------------------------------------------------------------
# Small-Model Real Numerical Witness (2L, H=64, pure NumPy, deterministic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SmallTransformerSpec:
    n_layers: int = 2
    hidden: int = 64
    ffn: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    vocab_size: int = 256
    seq_len: int = 16

    @property
    def head_dim(self) -> int:
        return self.hidden // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def layer_shapes(self) -> dict[str, tuple[int, ...]]:
        h, f, kv = self.hidden, self.ffn, self.kv_dim
        return {
            "norm1": (h,),
            "wq": (h, h),
            "wk": (h, kv),
            "wv": (h, kv),
            "wo": (h, h),
            "norm2": (h,),
            "w_gate": (h, f),
            "w_up": (h, f),
            "w_down": (f, h),
        }

    @property
    def layer_param_elems(self) -> int:
        return sum(int(math.prod(sh)) for sh in self.layer_shapes.values())


class SmallTransformerModel:
    """Real 2-layer Transformer (RMSNorm + GQA causal attention + SwiGLU + LM head) in pure NumPy.

    Used by the CPU split-replay worker to run real numerical forward passes over the candidate's
    actual delta apply/revert sequence, catching forgotten `revert_sparse_delta`, wrong teacher
    application, or corrupted weights via per-request logprob digests.
    """

    def __init__(self, spec: SmallTransformerSpec | None = None, seed: int = 777):
        self.spec = spec or SmallTransformerSpec()
        rng = np.random.default_rng(seed)
        h, v = self.spec.hidden, self.spec.vocab_size
        self.embed = (rng.normal(0.0, 0.25, size=(v, h))).astype(np.float32)
        self.final_norm = np.ones((h,), dtype=np.float32)
        self.lm_head = (rng.normal(0.0, 0.25, size=(h, v))).astype(np.float32)

        self.base_layers: list[np.ndarray] = []
        for _ in range(self.spec.n_layers):
            parts = []
            for name, shape in self.spec.layer_shapes.items():
                if name.startswith("norm"):
                    parts.append(np.ones(shape, dtype=np.float32).ravel())
                else:
                    parts.append(rng.normal(0.0, 0.15, size=shape).astype(np.float32).ravel())
            self.base_layers.append(np.concatenate(parts).astype(np.float32))

        self._slices: list[tuple[str, int, int, tuple[int, ...]]] = []
        off = 0
        for name, shape in self.spec.layer_shapes.items():
            sz = int(math.prod(shape))
            self._slices.append((name, off, off + sz, shape))
            off += sz

    def clone_base_layers(self) -> list[np.ndarray]:
        return [arr.copy() for arr in self.base_layers]

    def build_synthetic_deltas(
        self,
        n_teachers: int,
        seed: int = 2026,
        sparse_ratio: float = 0.12,
        scale: float = 0.14,
    ) -> list[SparseDelta]:
        """Fast in-memory generation of `n_teachers` deterministic sparse deltas for the small model."""
        rng = np.random.default_rng(seed)
        lpe = self.spec.layer_param_elems
        k = max(64, min(lpe, int(lpe * sparse_ratio)))
        blk = compute_layer_block_bytes(k, DTYPE_BF16)
        deltas: list[SparseDelta] = []
        for t in range(n_teachers):
            trng = np.random.default_rng(int(seed) + t * 10007)
            idxs = []
            vals = []
            for _li in range(self.spec.n_layers):
                i_arr, v_arr = _generate_layer_arrays(trng, k, lpe, DTYPE_BF16, scale)
                idxs.append(i_arr)
                vals.append(v_arr)
            hdr = DeltaHeader(
                teacher_id=t,
                n_layers=self.spec.n_layers,
                k_per_layer=k,
                layer_param_elems=lpe,
                value_dtype=DTYPE_BF16,
                layer_block_bytes=blk,
                payload_bytes=blk * self.spec.n_layers,
                total_file_bytes=HEADER_BYTES + blk * self.spec.n_layers,
                seed=int(seed),
                scale=float(scale),
                payload_sha256="0" * 64,
            )
            deltas.append(SparseDelta(header=hdr, indices=idxs, values=vals))
        return deltas

    def prompt_tokens(self, prompt_seed: int, seq_len: int | None = None) -> np.ndarray:
        L = seq_len if seq_len is not None else self.spec.seq_len
        rng = np.random.default_rng(int(prompt_seed) & 0xFFFFFFFF)
        return rng.integers(0, self.spec.vocab_size, size=(L,), dtype=np.int64)

    def _unpack_layer(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        return {name: flat[a:b].reshape(shape) for name, a, b, shape in self._slices}

    @staticmethod
    def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return x * inv * w

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def forward_logprobs(self, slot_layers: Sequence[np.ndarray], token_ids: np.ndarray) -> np.ndarray:
        """Compute per-position next-token logprobs [T-1] for `token_ids` using `slot_layers`."""
        T = int(token_ids.shape[0])
        h = self.embed[token_ids]  # [T, H]
        n_heads = self.spec.n_heads
        n_kv = self.spec.n_kv_heads
        d_head = self.spec.head_dim
        repeat = n_heads // n_kv
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

        for li in range(self.spec.n_layers):
            w = self._unpack_layer(slot_layers[li])
            x = self._rmsnorm(h, w["norm1"])
            q = (x @ w["wq"]).reshape(T, n_heads, d_head).transpose(1, 0, 2)       # [nh, T, dh]
            k = (x @ w["wk"]).reshape(T, n_kv, d_head).transpose(1, 0, 2)          # [nkv, T, dh]
            v = (x @ w["wv"]).reshape(T, n_kv, d_head).transpose(1, 0, 2)
            k = np.repeat(k, repeat, axis=0)                                        # [nh, T, dh]
            v = np.repeat(v, repeat, axis=0)
            scores = np.matmul(q, k.transpose(0, 2, 1)) * (1.0 / math.sqrt(d_head)) + mask[None, :, :]
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn = np.matmul(probs, v).transpose(1, 0, 2).reshape(T, self.spec.hidden)
            h = h + attn @ w["wo"]

            x2 = self._rmsnorm(h, w["norm2"])
            ff = (self._silu(x2 @ w["w_gate"]) * (x2 @ w["w_up"])) @ w["w_down"]
            h = h + ff

        h = self._rmsnorm(h, self.final_norm)
        logits = h[:-1] @ self.lm_head  # [T-1, V]
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        log_z = np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
        log_probs = logits - log_z
        targets = token_ids[1:]
        return log_probs[np.arange(T - 1), targets].astype(np.float32)

    def score_request(self, slot_layers: Sequence[np.ndarray], prompt_seed: int) -> dict:
        """Return per-request numeric logprob summary and digest."""
        toks = self.prompt_tokens(prompt_seed)
        lp = self.forward_logprobs(slot_layers, toks)
        quant = [round(float(x), 4) for x in lp.tolist()]
        digest = sha256(json.dumps(quant, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        return {
            "sum_logprob": float(np.sum(lp)),
            "logprobs": [float(x) for x in lp.tolist()],
            "logprob_digest": digest,
        }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory on local NVMe")
    p.add_argument("--preset", choices=("prod", "small"), default="prod")
    p.add_argument("--n-teachers", type=int, default=32)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--min-delta-gib", type=float, default=2.5)
    p.add_argument("--max-delta-gib", type=float, default=3.2)
    p.add_argument("--sparse-ratio", type=float, default=None)
    p.add_argument("--dtype", choices=("bf16", "fp8"), default="bf16")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--base-model", type=str, default="Qwen3.5-35B-A3B")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)

    if args.verify_only:
        manifest = verify_manifest(args.out_dir, check_file_sha256=True)
        print(
            f"[verify ok] dir={args.out_dir} teachers={manifest['n_teachers']} "
            f"manifest_sha256={manifest['manifest_sha256']}"
        )
        return

    dt = DTYPE_BF16 if args.dtype == "bf16" else DTYPE_FP8_SCALED
    manifest = generate_delta_set(
        args.out_dir,
        preset=args.preset,
        n_teachers=args.n_teachers,
        n_layers=args.n_layers,
        min_delta_gib=args.min_delta_gib,
        max_delta_gib=args.max_delta_gib,
        sparse_ratio=args.sparse_ratio,
        value_dtype=dt,
        seed=args.seed,
        base_model_name=args.base_model,
    )
    total_gib = sum(e["total_file_bytes"] for e in manifest["teachers"]) / (2**30)
    print(
        f"[generated] dir={args.out_dir} preset={args.preset} teachers={manifest['n_teachers']} "
        f"total={total_gib:.3f} GiB manifest_sha256={manifest['manifest_sha256']}"
    )


if __name__ == "__main__":
    main()
