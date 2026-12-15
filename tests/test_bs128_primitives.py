"""No GPU or model data. Parent may run these in a CPU torch environment."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gpu_unit'), str(ROOT / 'pkg')]
from bs128_numeric import Collective, delta
from bs128_primitives import MissingPrimitive, Tape, run_prefix, _normalize, _prefill


class PrimitiveReplay(unittest.TestCase):
    def test_digest_covers_state_shape_and_output(self):
        inputs = dict(state=torch.zeros(1, 4, 8, 8, dtype=torch.bfloat16),
                      v=torch.ones(1, 8, 4, 8, dtype=torch.bfloat16))
        def produce(op, x):
            return dict(state=x['state'] + 1, output=x['v'] * 2)
        writer = Tape({}, produce)
        expected = writer('extend', inputs)
        read = Tape(writer.records)
        self.assertTrue(torch.equal(read('extend', inputs)['output'], expected['output']))
        with self.assertRaises(MissingPrimitive):
            read('extend', dict(inputs, state=expected['state']))
        with self.assertRaises(MissingPrimitive):
            read('extend', dict(inputs, v=inputs['v'].reshape(1,4,8,8)))
        with self.assertRaises(MissingPrimitive):
            read('decode', inputs)
        expected['state'].zero_()
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            read('extend', inputs)

    def test_closed_prefix_and_first_changed_token(self):
        # Tiny deterministic leaf. No production evidence is accepted from it.
        def produce(op, x):
            if op == 'fa3':
                return dict(output=x['q'].bfloat16())
            if op == 'decode':
                return dict(output=x['v'], state=x['state'])
            q, k, v = _normalize(*(x[name][0] for name in ('q','k','v')))
            y, s = _prefill(q, k, v, x['g'][0].exp(), x['beta'][0].float(),
                            x['state'], torch.empty_like(x['state']))
            return dict(output=y.unsqueeze(0), state=s)
        pages = SimpleNamespace(allocated_pages=lambda *_: torch.ones(1, 1, dtype=torch.int32))
        with patch.dict(sys.modules, decode_page_table=pages):
            writer = Tape({}, produce)
            prompt = list(range(9))
            whole = run_prefix(prompt, [9], 1, writer)
            split = run_prefix(prompt, [4, 9], 1, writer)
            again = run_prefix(prompt, [4, 9], 1, Tape(writer.records))
            self.assertTrue(torch.equal(split['states'][9], again['states'][9]))
            first = delta(whole['outputs'], split['outputs'])
            self.assertGreater(first['changed'], 0)
            self.assertGreaterEqual(first['first_index'], 4*1024)
            for ends, dp in (([2,9],1), ([4,9],2)):
                with self.assertRaises(MissingPrimitive):
                    run_prefix(prompt, ends, dp, Tape(writer.records))
            with self.assertRaises(ValueError):
                run_prefix(prompt, [4,4,9], 1, writer)

    def test_deferred_collectives_consume_actual_aliases(self):
        pending, outputs = {}, []
        for rank in reversed(range(4)):
            group = Collective(tuple(range(4)), rank, pending)
            values = torch.arange(8).float() * (rank+1)
            part = values.chunk(4)[rank]
            group.reduce_scatter_tensor(part, values)
            outputs.append(torch.empty_like(values))
            group.all_gather_into_tensor(outputs[-1], part)
        Collective.finish(pending)
        for x in outputs:
            torch.testing.assert_close(x, torch.arange(8).float()*10)


if __name__ == '__main__':
    unittest.main()
