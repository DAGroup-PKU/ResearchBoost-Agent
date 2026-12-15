"""Rank-local latency for the calibrated BF16 Triton expert core."""
import numpy as np


def work(counts):
    counts = np.asarray(counts)
    return (1, int(np.any(counts)), np.count_nonzero(counts), ((counts + 15) // 16).sum())


class ExpertCost:
    def __init__(self, calibration):
        self.geometry = tuple(calibration[k] for k in ("rows", "width", "intermediate", "slots", "topk"))
        entries = calibration["entries"]
        design = np.array([work(row["counts"]) for row in entries])
        durations = np.array([row["median_us"] for row in entries])
        self.coefficients = np.linalg.lstsq(design / durations[:, None], np.ones(len(entries)), rcond=None)[0]
        if np.any(self.coefficients < 0):
            raise ValueError("Calibration did not give a monotone expert cost")

    def duration(self, geometry, counts):
        if tuple(geometry) != self.geometry:
            return None
        if len(counts) != geometry[3] or any(n < 0 or n > geometry[0] for n in counts):
            raise ValueError("Invalid post-dispatch expert histogram")
        return float(self.coefficients @ work(counts))
