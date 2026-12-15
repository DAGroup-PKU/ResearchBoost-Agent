"""Run the archived scheduler loops on measured CPU phases and a virtual forward stream."""
from statistics import median
from types import SimpleNamespace

import numpy as np


def replay_scheduler(profile, device_us, *, overlap, arrivals=None):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    phases = np.asarray(profile["ranks"], dtype=float)
    if phases.shape != (16, 7, 32, 2) or not np.all(np.isfinite(phases) & (phases >= 0)):
        raise ValueError("Expected paired receive and metadata observations for all ranks")
    if not np.isfinite(device_us) or device_us <= 0:
        raise ValueError("Expected a calibrated device critical path")
    if arrivals is not None:
        if any(arrivals[k] != profile[k] for k in ("dp", "interval")) or arrivals["ranks"] != 16:
            raise ValueError("Queue observations and host timings use different configurations")
        submitted, delivered = (np.asarray(arrivals[k]) for k in ("arrivals", "delivered"))
        if (submitted.ndim != 1 or submitted.size == 0 or delivered.shape != submitted.shape
                or submitted.dtype.kind not in "iu" or delivered.dtype.kind not in "iu"
                or np.any(submitted < 1) or np.any(delivered > 32) or np.any(submitted > delivered)
                or np.any(submitted[1:] < submitted[:-1]) or np.any(delivered[1:] < delivered[:-1])):
            raise ValueError("Invalid queue delivery observations")
    class Batch(SimpleNamespace):
        def copy(self):
            return Batch(**vars(self))

    class Worker:
        last_batch = None
        running_batch = None
        _engine_paused = False
        enable_unified_memory = False
        is_generation = True
        require_mlp_sync = profile["dp"] == 2
        is_disable_overlap_for_batch = Scheduler.is_disable_overlap_for_batch
        launch_batch_sample_if_needed = Scheduler.launch_batch_sample_if_needed

        def __init__(self, timings):
            self.timings = timings
            self.host = np.zeros(16)
            self.finished = []
            self.dispatch_gaps = []
            self.poll_started = []
            self.poll_finished = []
            self.processed = []

        @property
        def gracefully_exit(self):
            return len(self.finished) == self.timings.shape[1]

        def ingest_requests(self):
            if arrivals is not None:
                self.poll_started.append(self.host.copy())
            self.host += self.timings[:, len(self.finished), 0]
            if arrivals is not None:
                self.poll_finished.append(self.host.copy())

        def get_next_batch_to_run(self, **kwargs):
            step = len(self.finished)
            self.host += self.timings[:, step, 1]
            batch = Batch(step=step, forward_mode=ForwardMode.DECODE, is_extend_in_batch=False,
                          spec_algorithm=SimpleNamespace(is_none=lambda: True))
            return SimpleNamespace(running_batch=batch, batch_to_run=batch)

        def run_batch(self, batch):
            # Graph-level approximation: start when all hosts and the forward stream are ready.
            start = max(self.host.max(), self.finished[-1] if self.finished else 0.)
            if self.finished:
                self.dispatch_gaps.append(float(start - self.finished[-1]))
            self.finished.append(float(start + device_us))
            return SimpleNamespace(step=batch.step, delay_sample_func=None)

        def _apply_war_barrier(self):
            # The device timeline is ordered. Enqueuing a CUDA stream wait does not fence the CPU.
            pass

        def process_batch_result(self, batch, result):
            if batch.step != result.step:
                raise ValueError("Native loop processed an unmatched batch result")
            self.host = np.maximum(self.host, self.finished[result.step])
            self.processed.append(result.step)

    rates = []
    gaps = []
    waits = []
    for timings in phases.transpose(1, 0, 2, 3):
        worker = Worker(timings)
        loop = Scheduler.event_loop_overlap if overlap else Scheduler.event_loop_normal
        loop(worker)
        if worker.processed != list(range(31 if overlap else 32)):
            raise ValueError("Unexpected result-consumption schedule")
        step_us = (worker.finished[-1] - worker.finished[0]) / 31
        if not np.isclose(step_us, device_us + np.mean(worker.dispatch_gaps)):
            raise ValueError("Dispatch gaps and device duration do not account for the window")
        rates.append(step_us)
        gaps.append(worker.dispatch_gaps)
        if arrivals is not None:
            # Requests arrive at a replica leader immediately before that iteration polls.
            # Completion here is the return from the receiver on the last rank of its replica.
            starts, ends = np.array(worker.poll_started), np.array(worker.poll_finished)
            width = 16 // profile["dp"]
            waits.append([(np.max(ends[delivered-1, base:base+width], axis=1)
                           - starts[submitted-1, base]).tolist() for base in range(0, 16, width)])
    result = dict(covered_steady_step_us=median(rates), windows_us=rates,
                device_us=device_us, overlap=overlap, dispatch_gaps_us=gaps)
    if arrivals is not None:
        result["receiver_wait_us"] = waits
    return result
