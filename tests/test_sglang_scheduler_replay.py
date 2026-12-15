"""Check queue depth, CPU stalls and graph completion under both archived loops."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_scheduler_replay import replay_scheduler


if __name__ == "__main__":
    for dp in (1, 2):
        rows = np.zeros((16, 7, 32, 2))
        rows[15, :, :, :] = [2, 3]
        profile = dict(dp=dp, ranks=rows)
        for overlap, expected in ((True, 10), (False, 15)):
            result = replay_scheduler(profile, 10, overlap=overlap)
            assert result["windows_us"] == [expected] * 7, result
            assert result["dispatch_gaps_us"] == [[expected - 10] * 31] * 7
        rows[15, :, :, 1] = 18
        assert replay_scheduler(profile, 10, overlap=True)["covered_steady_step_us"] == 20
    rows[:] = [2, 3]
    profile = dict(dp=2, interval=2, ranks=rows)
    arrivals = dict(dp=2, interval=2, ranks=16, arrivals=[1, 2], delivered=[2, 2])
    for overlap, expected in ((False, [17, 2]), (True, [7, 2])):
        result = replay_scheduler(profile, 10, overlap=overlap, arrivals=arrivals)
        assert result["receiver_wait_us"] == [[expected, expected]] * 7
    print("Both native loops matched device-bound and host-bound controls")
