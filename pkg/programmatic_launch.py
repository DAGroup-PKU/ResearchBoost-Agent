"""Same-stream launch timing for measured CUDA programmatic dependencies."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LaunchEdge:
    # Earliest observed successor launch, expressed from the predecessor start.
    release_fraction: float
    gap_us: float

    def __post_init__(self):
        if not 0 <= self.release_fraction <= 1 or not isfinite(self.gap_us) or self.gap_us < 0:
            raise ValueError("Invalid measured launch dependency")
        if self.release_fraction < 1 and self.gap_us:
            raise ValueError("An overlapping launch cannot have an idle gap")

    @classmethod
    def observed(cls, duration_us, next_start_us):
        if not isfinite(duration_us) or duration_us <= 0 or not isfinite(next_start_us) or next_start_us < 0:
            raise ValueError("Invalid profiler timestamps")
        return cls(min(1., next_start_us / duration_us), max(0., next_start_us - duration_us))


@dataclass(frozen=True)
class SideLaunch:
    after_index: int
    before_index: int
    duration_us: float


def stream_span(kernels, edges, side=None):
    """Elapsed time through the last completion, including earlier long-running kernels."""
    start = finish = 0.
    side_end = None
    if side and (not 0 <= side.after_index < side.before_index < len(kernels)
                 or not isfinite(side.duration_us) or side.duration_us <= 0):
        raise ValueError("Invalid side-stream dependency")
    previous = None
    for i, (name, us) in enumerate(kernels):
        if not isfinite(us) or us <= 0:
            raise ValueError("Missing or invalid kernel duration")
        if previous is not None:
            prev_name, prev_us = previous
            edge = edges[(prev_name, name)]
            start += edge.release_fraction * prev_us + edge.gap_us
        if side and i == side.before_index:
            start = max(start, side_end)
        finish = max(finish, start + us)
        if side and i == side.after_index:
            side_end = finish + side.duration_us
        previous = name, us
    return finish
