"""Benchmark container startup hook; mounted read-only as sitecustomize.py."""
import os
from pathlib import Path
import sys

if os.environ.get('BS8_CLIENT_ATTEST') and Path(sys.argv[0]).name == 'tpot8.py':
    from bs8_client import install
    install(os.environ['BS8_CLIENT_ATTEST'], os.environ.get('BS8_CLIENT_CAPTURE') == '1')

if os.environ.get('BS8_SERVER_WITNESS'):
    # Record the actual module origins from code execution, rather than a
    # package found by a separate process with a different sys.path.
    directory = Path(os.environ['BS8_SERVER_WITNESS'])
    def loaded(event, args):
        if event == 'exec':
            file = args[0].co_filename
            if (file.endswith(('/sglang/__init__.py', '/sglang/srt/models/qwen3_5.py',
                               '/sglang/srt/models/qwen2_moe.py', '/sglang/srt/layers/quantization/unquant.py'))
                    and not file.endswith('/smg_grpc_servicer/sglang/__init__.py')):
                with (directory/f'{os.getpid()}.paths').open('a') as stream:
                    print(Path(file).resolve(), file=stream)
    sys.addaudithook(loaded)
