"""Loaded only in the timed benchmark client process; never rewrite generation requests."""
import atexit
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


def install(directory, capture):
    import requests
    pending = []
    send = requests.Session.send

    def observe(self, request, *args, **kwargs):
        response = send(self, request, *args, **kwargs)
        if request.method != 'POST' or not urlsplit(request.url).path.rstrip('/').endswith('/generate'):
            return response
        response.raise_for_status()
        lines = []
        pending.append((request, lines))
        if capture:
            # Observe exactly the chunks consumed by tpot8.py. Do not call
            # response.json() or consume a streaming response twice.
            iterate = response.iter_lines
            def record(*a, **kw):
                for line in iterate(*a, **kw):
                    lines.append(line)
                    yield line
            response.iter_lines = record
        return response

    def flush():
        result = []
        for request, lines in pending:
            result.append((json.loads(request.body), parse_stream(lines) if capture else None))
        with (Path(directory)/f'client-{os.getpid()}.json').open('x') as stream:
            json.dump(result, stream, allow_nan=False)

    requests.Session.send = observe
    atexit.register(flush)


def parse_stream(lines):
    # SGLang can stream incremental or cumulative log-probability arrays.
    tokens, rid, last = [], None, None
    for line in lines:
        text = (line.decode() if isinstance(line, bytes) else line).strip()
        if not text.startswith('data:') or text[5:].strip() == '[DONE]':
            continue
        meta = json.loads(text[5:])['meta_info']
        if not meta['id'] or (rid is not None and meta['id'] != rid):
            raise ValueError('Request changed within stream')
        rid = meta['id']
        n = meta['completion_tokens']
        chunk = [v[1] for v in meta.get('output_token_logprobs', [])]
        if len(chunk) == n and chunk[:len(tokens)] == tokens:
            tokens = chunk
        elif len(tokens) + len(chunk) == n:
            tokens.extend(chunk)
        else:
            raise ValueError('Missing or conflicting sampled tokens')
        last = meta
    if last is None:
        raise ValueError('No sampled token stream')
    return dict(meta_info=dict(id=rid, prompt_tokens=last['prompt_tokens'], completion_tokens=len(tokens),
                               output_token_logprobs=[[None, token] for token in tokens]))
