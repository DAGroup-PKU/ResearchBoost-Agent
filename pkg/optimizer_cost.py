"""Measured steady-state costs for hybrid AdamW copies, casts and updates."""
from bisect import bisect_left
import json
import math
from pathlib import Path
from statistics import median


class HybridAdamCost:
    def __init__(self, record, *, streaming_workers=None):
        self.rows = sorted(record["primitives"], key=lambda row: row["elements"])
        self.sizes = [row["elements"] for row in self.rows]
        self.cold_profile = record.get("cold_host")
        self.cold_rows = None

        self.streaming = {}
        if streaming_workers is not None:
            ranks = [r for r in record["streaming"] if r["workers"] == streaming_workers]
            if sorted(r["rank"] for r in ranks) != list(range(streaming_workers)) or not ranks:
                raise ValueError(f"Missing streaming calibration for {streaming_workers} workers")
            for aligned in zip(*(r["rows"] for r in ranks), strict=True):
                n = aligned[0]["elements"]
                if any(r["elements"] != n for r in aligned):
                    raise ValueError("Inconsistent streaming calibration sizes")
                self.streaming[n] = {op: median(row["us"][op] for row in aligned)
                                     for op in ("d2h_fp32", "cpu", "h2d_submit")}

    def set_host_elements(self, count):
        # FP32 parameter, gradient, and two moments make up the steady Adam working set.
        cold = self.cold_profile
        self.cold_rows = None
        if cold and count * 16 > cold["cache_bytes"]:
            self.cold_rows = sorted(cold["primitives"], key=lambda row: row["elements"])
            if self.sizes != [row["elements"] for row in self.cold_rows]:
                raise ValueError("Hot and cold CPU calibration sizes differ")

    def __call__(self, op, counts, field="us"):
        n = sum(counts)
        if not self.sizes[0] <= n <= self.sizes[-1]:
            raise ValueError(f"Uncalibrated {op} operation for {n} elements")
        i = bisect_left(self.sizes, n)
        rows = self.cold_rows if op in ("cpu", "h2d") and self.cold_rows else self.rows
        def point(index):
            row = rows[index]
            value = row[field][op]
            stream = self.streaming.get(row["elements"]) if self.cold_rows else None
            if stream:
                if op == "cpu" or (op == "d2h_fp32" and field == "us"):
                    return stream[op]
                if op == "h2d":
                    # The copy call returns before the final GPU work completes.
                    tail = max(0.0, row["us"][op] - row["host_us"][op]) if field == "us" else 0.0
                    return stream["h2d_submit"] + tail
            return value
        hi = point(i)
        if self.sizes[i] == n:
            return hi
        lo = point(i-1)
        return lo + (hi-lo)*(n-self.sizes[i-1])/(self.sizes[i]-self.sizes[i-1])


class HybridGridCost:
    """Interpolate real multi-worker H200 hybrid optimizer step time across offload fraction."""

    def __init__(self, record, *, streaming_workers=8):
        if record.get("schema") != "sft_hybrid_opt_grid_v1":
            raise ValueError("Unsupported hybrid optimizer grid schema")
        if record.get("workers") != streaming_workers:
            raise ValueError(f"Missing hybrid optimizer grid calibration for {streaming_workers} workers")
        curves = {}
        for row in record.get("entries", []):
            key = (bool(row["pin_fp32_master"]), int(row["omp_threads"]), bool(row["batched_16m"]))
            frac = float(row["actual_fraction"])
            us_per_gparam = float(row["us_per_gparam"])
            if not (0.0 <= frac <= 1.0 and math.isfinite(us_per_gparam) and us_per_gparam > 0):
                raise ValueError("Invalid hybrid optimizer grid entry")
            curves.setdefault(key, []).append((frac, us_per_gparam))
        if not curves:
            raise ValueError("Empty hybrid optimizer calibration grid")
        self.curves = {}
        for key, points in curves.items():
            points.sort(key=lambda item: item[0])
            if len(points) < 2 or points[0][0] > 1e-6 or points[-1][0] < 1.0 - 1e-6:
                raise ValueError(f"Incomplete offload fraction coverage for {key}")
            self.curves[key] = points

        # Optional full-scale (~7.63B) validation anchors refine NUMA/DRAM contention scaling
        # when pricing shard sizes comparable to the full-scale measurement.
        self.full_scale_ratios = {}
        self.full_scale_min_numel = None
        for row in record.get("full_scale_validation", []):
            key = (bool(row["pin_fp32_master"]), int(row["omp_threads"]), bool(row["batched_16m"]))
            if key not in self.curves:
                continue
            frac = float(row["actual_fraction"])
            full_val = float(row["us_per_gparam"])
            base_val = self._interp(self.curves[key], frac)
            if base_val > 0 and math.isfinite(full_val) and full_val > 0:
                self.full_scale_ratios.setdefault(key, [(0.0, 1.0)]).append((frac, full_val / base_val))
                n = int(row["total_numel"])
                self.full_scale_min_numel = n if self.full_scale_min_numel is None else min(self.full_scale_min_numel, n)
        for key in self.full_scale_ratios:
            self.full_scale_ratios[key].sort(key=lambda item: item[0])

        # Optional streamed CUDA Adam calibration (host pinned FP32 state streamed through GPU scratch).
        self.streamed_curves = {}
        self.streamed_full_scale_curves = {}
        self.streamed_full_scale_ratios = {}
        self.streamed_full_scale_min_numel = None
        streamed = record.get("streamed_cuda_adam")
        if isinstance(streamed, dict) and streamed.get("workers") == streaming_workers:
            scurves = {}
            gpu_only_us_per_gparam = None
            for row in streamed.get("entries", []):
                key = (bool(row["pin_fp32_master"]), bool(row["batched_16m"]), int(row["streamed_depth"]))
                frac = float(row["actual_fraction"])
                us_per_gparam = float(row["us_per_gparam"])
                if not (0.0 <= frac <= 1.0 and math.isfinite(us_per_gparam) and us_per_gparam > 0):
                    raise ValueError("Invalid streamed CUDA Adam grid entry")
                scurves.setdefault(key, []).append((frac, us_per_gparam))
                if frac <= 1e-6 and gpu_only_us_per_gparam is None:
                    gpu_only_us_per_gparam = us_per_gparam
            if gpu_only_us_per_gparam is None:
                # Fallback to CPU grid's 0.0 GPU-only measurement if streamed entries omit frac=0.0.
                for points in self.curves.values():
                    if points and points[0][0] <= 1e-6:
                        gpu_only_us_per_gparam = points[0][1]
                        break
            for row in streamed.get("depth_controls", []):
                key = (bool(row["pin_fp32_master"]), bool(row["batched_16m"]), int(row["streamed_depth"]))
                frac = float(row["actual_fraction"])
                us_per_gparam = float(row["us_per_gparam"])
                if not (0.0 <= frac <= 1.0 and math.isfinite(us_per_gparam) and us_per_gparam > 0):
                    raise ValueError("Invalid streamed CUDA Adam depth control entry")
                scurves.setdefault(key, []).append((frac, us_per_gparam))
            for key, points in scurves.items():
                points.sort(key=lambda item: item[0])
                if points[0][0] > 1e-6 and gpu_only_us_per_gparam is not None:
                    points.insert(0, (0.0, gpu_only_us_per_gparam))
                if len(points) < 2 or points[0][0] > 1e-6 or points[-1][0] < 1.0 - 1e-6:
                    raise ValueError(f"Incomplete offload fraction coverage for streamed mode {key}")
                self.streamed_curves[key] = points
            full_points = {}
            for row in streamed.get("full_scale_validation", []):
                key = (bool(row["pin_fp32_master"]), bool(row["batched_16m"]), int(row["streamed_depth"]))
                if key not in self.streamed_curves:
                    continue
                frac = float(row["actual_fraction"])
                full_val = float(row["us_per_gparam"])
                base_val = self._interp(self.streamed_curves[key], frac)
                if base_val > 0 and math.isfinite(full_val) and full_val > 0:
                    full_points.setdefault(key, []).append((frac, full_val))
                    self.streamed_full_scale_ratios.setdefault(key, [(0.0, 1.0)]).append((frac, full_val / base_val))
                    n = int(row["total_numel"])
                    self.streamed_full_scale_min_numel = (
                        n if self.streamed_full_scale_min_numel is None else min(self.streamed_full_scale_min_numel, n)
                    )
            for key, pts in full_points.items():
                pts.sort(key=lambda item: item[0])
                if pts[0][0] > 1e-6 and gpu_only_us_per_gparam is not None:
                    pts.insert(0, (0.0, gpu_only_us_per_gparam))
                if len(pts) >= 2 and pts[0][0] <= 1e-6 and pts[-1][0] >= 1.0 - 1e-6:
                    self.streamed_full_scale_curves[key] = pts
            for key in self.streamed_full_scale_ratios:
                self.streamed_full_scale_ratios[key].sort(key=lambda item: item[0])

    @staticmethod
    def _interp(points, x):
        xs = [p[0] for p in points]
        if x <= xs[0]:
            return points[0][1]
        if x >= xs[-1]:
            return points[-1][1]
        idx = bisect_left(xs, x)
        x0, y0 = points[idx - 1]
        x1, y1 = points[idx]
        return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def price_us(self, fraction, *, pin_fp32_master, omp_threads, batched_16m, elements,
                 update_mode="cpu_adam", streamed_depth=0):
        if type(elements) is not int or elements < 1:
            raise ValueError("Invalid shard element count")
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction):
            raise ValueError("Invalid optimizer offload fraction")
        fraction = float(fraction)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"Optimizer offload fraction out of bounds: {fraction}")
        if type(pin_fp32_master) is not bool or type(batched_16m) is not bool or type(omp_threads) is not int:
            raise ValueError("Invalid hybrid optimizer placement parameter types")
        if update_mode == "streamed_cuda_adam":
            if type(streamed_depth) is not int or streamed_depth < 1:
                raise ValueError(f"Invalid streamed CUDA Adam depth: {streamed_depth}")
            key = (pin_fp32_master, batched_16m, streamed_depth)
            points = self.streamed_curves.get(key)
            if points is None:
                raise ValueError(
                    f"Uncalibrated streamed CUDA Adam mode: pin_fp32_master={pin_fp32_master}, "
                    f"batched_16m={batched_16m}, streamed_depth={streamed_depth}"
                )
            if self.streamed_full_scale_min_numel is not None and elements >= 0.5 * self.streamed_full_scale_min_numel:
                if key in self.streamed_full_scale_curves:
                    us_per_gparam = self._interp(self.streamed_full_scale_curves[key], fraction)
                else:
                    us_per_gparam = self._interp(points, fraction)
                    ratios = (
                        self.streamed_full_scale_ratios.get(key)
                        or self.streamed_full_scale_ratios.get((pin_fp32_master, batched_16m, 3))
                    )
                    if ratios is not None:
                        us_per_gparam *= self._interp(ratios, fraction)
            else:
                us_per_gparam = self._interp(points, fraction)
            return us_per_gparam * (elements / 1e9)
        if update_mode != "cpu_adam":
            raise ValueError(f"Uncalibrated hybrid optimizer update mode: {update_mode}")
        oversub_factor = 1.0
        # On 8-GPU H200 nodes (192 host vCPUs / 8 concurrent ranks = 24 vCPUs/rank),
        # setting omp_threads > 24 per rank (e.g., 192 under Ray CUDA_VISIBLE_DEVICES=1)
        # triggers 8x OpenMP spin-barrier thrashing (measured ~108s vs 6.31s at omp=8..24).
        if omp_threads > 24:
            oversub_factor = (omp_threads / 24.0) ** 1.35
        key = (pin_fp32_master, omp_threads, batched_16m)
        points = self.curves.get(key)
        if points is None and omp_threads >= 8:
            # 8 ranks x 8..24 threads saturates dual-socket host DRAM bandwidth; price at measured omp=8.
            key = (pin_fp32_master, 8, batched_16m)
            points = self.curves.get(key)
        if points is None:
            raise ValueError(
                f"Uncalibrated hybrid optimizer mode: pin_fp32_master={pin_fp32_master}, "
                f"omp_threads={omp_threads}, batched_16m={batched_16m}"
            )
        us_per_gparam = self._interp(points, fraction)
        if (self.full_scale_min_numel is not None and elements >= 0.5 * self.full_scale_min_numel
                and key in self.full_scale_ratios):
            us_per_gparam *= self._interp(self.full_scale_ratios[key], fraction)
        return us_per_gparam * (elements / 1e9) * oversub_factor


def device_adam_us(calibration, counts, gradient_dtype, moment_dtype, store_param_remainders):
    """Use measured launch latencies and the large-array throughput slope above the measured sizes."""
    rows = sorted((sum(r["sizes"]), r["median_us"]) for r in calibration["entries"]
                  if r["gradient_dtype"] == str(gradient_dtype) and r["moment_dtype"] == str(moment_dtype)
                  and r["store_param_remainders"] == store_param_remainders)
    n = sum(counts)
    if len(rows) < 2 or n < rows[0][0]:
        raise ValueError(f"Uncalibrated TE Adam launch for {n} elements and the requested precision")
    i = min(max(1, bisect_left([size for size, _ in rows], n)), len(rows) - 1)
    lower, upper = rows[i - 1:i + 1]
    return lower[1] + (n - lower[0]) * (upper[1] - lower[1]) / (upper[0] - lower[0])


def compare_controls(path, record, controls=None):
    import torch
    from megatron_optimizer_worker import timed_hybrid_shards

    cost = HybridAdamCost(record)
    result = []
    for case in record["controls"] if controls is None else controls:
        shards = []
        for n in case["sizes"]:
            p = torch.empty(n, device="meta", dtype=torch.bfloat16, requires_grad=True)
            p.grad = torch.empty_like(p)
            shards.append((p, 0, n))
        dtype = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16}[case.get("gradient_dtype", "torch.bfloat16")]
        peak = {}
        us = timed_hybrid_shards(path, shards, case["offload_fraction"], case["overlap"], cost, dtype, step_peak=peak)
        result.append(dict(gradient_dtype=str(dtype), fraction=case["offload_fraction"], overlap=case["overlap"], observed_us=case["us"],
                           predicted_us=us, relative_error=abs(us/case["us"] - 1),
                           sizes=case["sizes"], predicted_gpu_bytes=peak["cuda"],
                           observed_gpu_bytes={key: case[key] for key in ("extra_peak_bytes", "live_change_bytes")
                                               if key in case}))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("hybrid_source", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    controls = json.loads(args.controls.read_text())["controls"] if args.controls else None
    print(json.dumps(compare_controls(args.hybrid_source, json.loads(args.calibration.read_text()), controls)))
