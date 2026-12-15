"""Synthetic BS8 prompt generation and native benchmark transport witness."""
from hashlib import sha256
import json
from random import Random
from unittest.mock import patch


def synthetic(seed, length=8192):
    if type(seed) is not int or seed < 0 or type(length) is not int or length <= 0:
        raise ValueError('Invalid synthetic BS8 generator arguments')
    rng = Random(seed)
    return [[rng.randrange(512, 100000) for _ in range(length)] for _ in range(8)]


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def check_requests(exchanges, prompts, count, windows, *, capture=False):
    """Validate actual outbound JSON, not the name of a mounted prompt file."""
    expected = [digest(row) for row in prompts]
    if len(set(expected)) != 8:
        raise ValueError('Expected eight distinct synthetic prompts')
    observed, responses = [], {}
    for body, result in exchanges:
        rows = body['input_ids']
        if type(rows[0]) is int:
            rows = [rows]
        params = body['sampling_params']
        if isinstance(params, dict):
            params = [params] * len(rows)
        for prompt, sampling in zip(rows, params, strict=True):
            if (sampling.get('max_new_tokens') != count or sampling.get('temperature', 1.) != 1.
                    or sampling.get('top_k') != 20 or sampling.get('top_p') != .95
                    or sampling.get('ignore_eos') is not True or body.get('stream') is not True
                    or sampling.get('min_p', 0) != 0 or body.get('return_logprob') is not True):
                raise ValueError('Unmatched native decoding parameters')
            observed.append(digest(prompt))
        if capture:
            for prompt, out in zip(rows, result if isinstance(result, list) else [result], strict=True):
                meta = out['meta_info']
                rid = meta['id']
                tokens = [p[1] for p in meta['output_token_logprobs']]
                if (not rid or rid in responses or len(tokens) != count or meta['completion_tokens'] != count
                        or meta['prompt_tokens'] != len(prompt)):
                    raise ValueError('Incomplete native request')
                responses[rid] = dict(prompt=digest(prompt), tokens=tokens, length=len(prompt))
    if len(observed) != 8 * windows or any(sorted(observed[i:i+8]) != sorted(expected)
                                           for i in range(0, len(observed), 8)):
        raise ValueError('Native request stream differs from pinned prompts')
    return responses


def timed(bench, server, out, prompts, *, capture=False):
    """Attest the actual tpot8 subprocess; reject any unobserved transport."""
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        warmup, windows = (0, 1) if capture else (1, 3)
        with patch.dict(os.environ, BS8_CLIENT_ATTEST=folder, BS8_CLIENT_CAPTURE=str(int(capture))):
            file, run = bench.timed(server, 'visible', out, warmup=warmup, windows=windows)
        exchanges = [row for path in sorted(Path(folder).glob('client-*.json'))
                     for row in json.loads(path.read_text())]
    responses = check_requests(exchanges, prompts, bench.WL['max_new_tokens'], warmup+windows, capture=capture)
    if capture:
        if not run.get('valid') or len(run['W']) != 1:
            raise ValueError('Incomplete eager diagnostic window')
        by_prompt = {r['prompt']:r['tokens'] for r in responses.values()}
        requests = run['W'][0]['reqs']
        if sorted(x['index'] for x in requests) != list(range(8)) or any(
                x['ids'] != by_prompt[digest(prompts[x['index']])] for x in requests):
            raise ValueError('Streamed responses differ from benchmark client record')
    return file, run, responses


def witness(record, responses, step):
    """Tie each router row to a generated token of the observed prompt request."""
    rids = record['rids']
    if len(rids) != 8 or set(rids) != set(responses):
        raise ValueError('Unmatched request IDs in router capture')
    rows = []
    for rid, token, position, length in zip(rids, record['input_ids'].tolist(), record['positions'].tolist(),
                                             record['sequence_lengths'].tolist(), strict=True):
        response = responses[rid]
        index = response.get('start', 0) + step
        if (index < step or index >= len(response['tokens']) or position != response['length'] + index
                or position + 1 != length or token != response['tokens'][index]):
            raise ValueError('Router row is not the observed next decode input')
        rows.append([digest(rid), response['prompt'], position, token])
    return digest(rows)
