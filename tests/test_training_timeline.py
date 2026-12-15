"""Validate PP dependencies and attribution of a recomputed forward to backward."""
from pathlib import Path
import sys
import unittest

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from training_timeline import ddp_bucket_lookup, PhaseCosts, covered_pipeline_us, pp_pair_lookup, replay_pp_pair, replay_training_mesh


class TimelineTest(unittest.TestCase):
    def test_checkpoint(self):
        cost = PhaseCosts()
        x = torch.tensor(3., requires_grad=True)
        fn = cost.measured_call("square", torch.square, (2, 3))
        with cost.phase("forward", 0):
            y = checkpoint(fn, x, use_reentrant=True)
        with cost.phase("backward", 0):
            y.backward()
        self.assertEqual(cost.phases[0]["us"], {"square_fwd": 2})
        self.assertEqual(cost.phases[1]["us"], {"square_fwd": 2, "square_bwd": 3})
        self.assertEqual(x.grad.item(), 6)

    def test_missing_compute_is_preserved_across_rank_gather(self):
        recorder = PhaseCosts()
        with recorder.phase("forward", 1):
            recorder.add("embed", None)
            recorder.add("projection", 3.)
        streams = [[], recorder.activity]
        with self.assertRaisesRegex(ValueError, "rank 1: embed"):
            replay_training_mesh(streams, None, None)
        self.assertEqual(replay_training_mesh(streams, None, None, allow_partial=True), 3.)

    def test_pending_send_waits_for_receiver(self):
        left = [dict(us={"work": 1}), dict(peer=1, send_bytes=64, recv_bytes=0), dict(us={"work": 6})]
        right = [dict(us={"work": 10}), dict(peer=0, send_bytes=0, recv_bytes=64)]
        profile = dict(world=16, ranks_per_host=8, dtype="bfloat16",
                       entries=[dict(send_bytes=64, recv_bytes=0, median_max_rank_us=3)])
        lookup = pp_pair_lookup(profile)
        self.assertEqual(replay_pp_pair([left, right], lookup), 19)
        with self.assertRaisesRegex(ValueError, "calibration"):
            replay_pp_pair([left, right], lambda tx, rx: None)
        right[1]["recv_bytes"] = 32
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            replay_pp_pair([left, right], lookup)

    def test_pp_pair_prices_follow_measured_lane_and_wire_direction(self):
        pairs = [dict(members=[i, i+8], median_max_rank_us=i+1) for i in range(8)]
        profile = dict(world=16, ranks_per_host=8, dtype="bfloat16", shape=[16, 2], entries=[
            dict(send_bytes=64, recv_bytes=0, pairs=pairs)])
        lookup = pp_pair_lookup(profile, per_pair=True)
        streams = [[] for _ in range(16)]
        for i in (0, 5):
            meta = dict(shape=(16, 2), dtype="bfloat16", members=(i, i+8))
            streams[i].append(dict(peer=i+8, send_bytes=64, recv_bytes=0, **meta))
            streams[i+8].append(dict(peer=i, send_bytes=0, recv_bytes=64, **meta))
        self.assertEqual(replay_training_mesh(streams, lookup, None, per_pair=True), 6)
        self.assertIsNone(lookup(64, 0, (0, 8), (32, 1), "bfloat16"))
        self.assertIsNone(lookup(64, 0, (0, 8), (16, 2), "float16"))
        self.assertIsNone(lookup(0, 64, (0, 8), (16, 2), "bfloat16"))
        streams[8][0]["members"] = (0, 9)
        with self.assertRaisesRegex(ValueError, "mapping"):
            replay_training_mesh(streams, lookup, None, per_pair=True)

    def test_overlap_with_delayed_collective_peer(self):
        gather = dict(launch=0, members=[0, 1], op="gather", nbytes=512)
        a = [gather, dict(compute_us=15), dict(wait=0), dict(peer=1, send_bytes=8, recv_bytes=0)]
        b = [dict(compute_us=12), gather, dict(compute_us=3), dict(wait=0),
             dict(peer=0, send_bytes=0, recv_bytes=8)]
        # Rank 1 reaches gather at 12. The collective then overlaps local work until t=22.
        bucket = lambda op, size, nbytes: 10 if (op, size, nbytes) == ("gather", 2, 512) else None
        self.assertEqual(replay_training_mesh([a, b], lambda tx, rx: 4, bucket), 26)
        with self.assertRaisesRegex(ValueError, "participant"):
            replay_training_mesh([a[:-1], []], lambda *_: 0, bucket)
        with self.assertRaisesRegex(ValueError, "Unconsumed"):
            replay_training_mesh([[gather], [gather]], lambda *_: 0, bucket)
        with self.assertRaisesRegex(ValueError, "calibration"):
            replay_training_mesh([a, b], lambda *_: 0, lambda *_: None)

    def test_ep_exchange_waits_even_when_looking_at_partial_cost(self):
        streams = []
        for before, after, cost in [(8, 1, 2), (2, 7, 3)]:
            events = PhaseCosts()
            with events.phase("forward", 0):
                events.add("before", before)
                events.add("dispatch", cost, expert_group=[0, 1])
                events.add("after", after)
            streams.append(events.activity)
        self.assertEqual(replay_training_mesh(streams, None, None), 18)
        for stream in streams:
            stream[1].update(unpriced="dispatch", elapsed_us=None)
        self.assertEqual(replay_training_mesh(streams, None, None, allow_partial=True), 15)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            replay_training_mesh(streams, None, None)

    def test_training_bucket_topology_dtype_and_reduction(self):
        profile = dict(ranks_per_host=8, entries=[
            dict(op="reduce_scatter", ranks=8, bytes=512, dtype="bfloat16", reduction=op, median_max_rank_us=us)
            for op, us in (("sum", 10), ("avg", 12))])
        native = ddp_bucket_lookup(profile)
        launch = dict(launch=0, members=list(range(8, 16)), op="reduce_scatter", nbytes=512,
                      reduction="avg", dtype="bfloat16")
        streams = [[] for _ in range(8)] + [[launch, dict(wait=0)] for _ in range(8)]
        self.assertEqual(replay_training_mesh(streams, None, None, native_bucket_us=native), 12)
        self.assertEqual(native(dict(launch, reduction="sum")), 10)
        self.assertIsNone(native(dict(launch, async_op=False)))
        profile["entries"].append(dict(profile["entries"][1], async_op=False, median_max_rank_us=19))
        self.assertEqual(ddp_bucket_lookup(profile)(dict(launch, async_op=False)), 19)
        self.assertIsNone(native(dict(launch, dtype="float32")))
        self.assertIsNone(native(dict(launch, members=list(range(4, 12)))))
        streams[-1] = [dict(launch, reduction="sum"), dict(wait=0)]
        with self.assertRaisesRegex(ValueError, "disagreement"):
            replay_training_mesh(streams, None, None, native_bucket_us=native)

    def test_stage_order(self):
        def stage(events):
            return [dict(direction=d, microbatch=m, us={"work": t}) for d, m, t in events]
        first = stage([("forward",0,2),("forward",1,2),("backward",0,3),("backward",1,3)])
        second = stage([("forward",0,5),("backward",0,7),("forward",1,5),("backward",1,7)])
        self.assertEqual(covered_pipeline_us([first, second]), 29)
        with self.assertRaises(ValueError):
            covered_pipeline_us([first, second[:-1]])


if __name__ == "__main__":
    unittest.main()
