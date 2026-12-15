"""Untrusted coverage probe. No calibration, workload or scoring interface."""
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pkg'))


def probe():
    manifest = json.loads(Path('/tree/switches.json').read_text())
    os.environ.update(manifest['environment'])
    from sglang_decode import decode_events
    from sglang.srt.server_args import prepare_server_args
    server = prepare_server_args(['--model-path', '/model', '--device', 'cpu', '--tp', '8', '--ep', '8',
                                  *manifest['server_args']])
    torch.set_num_threads(1)
    scores = torch.randn((60, 8, 512), generator=torch.Generator().manual_seed(147), dtype=torch.bfloat16)
    for rank in range(8):
        trace = decode_events('/model', 8, 8, lambda layer, rows, experts: scores[layer], rank=rank,
                              page_size=server.page_size or 64, scheduler_recv_interval=server.scheduler_recv_interval,
                              chunked_prefill_size=server.chunked_prefill_size,
                              sequence_lengths=[8193]*8, page_decode_steps=32, include_logits=True,
                              temperature=1., top_k=20, top_p=.95, prepared_nvls=True,
                              sampled_logprobs=True, sampler_multicast=True, mamba_pool_size=17,
                              typed_collectives=True, sampler_request_capacity=16)
        if not trace:
            raise ValueError('No observable decode')


if __name__ == '__main__':
    probe()
