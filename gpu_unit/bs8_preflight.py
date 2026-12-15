"""Fail closed on any mismatch between the original BS8 recipe and the mounted target."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

MODEL = Path('/opt/researchboost/assets/Qwen3.5-35B-A3B')
GEOMETRY = dict(hidden_size=4096, num_experts=512, num_experts_per_tok=10,
                num_hidden_layers=60, moe_intermediate_size=1024)


def check_model(path, signature):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != signature:
        raise RuntimeError('Wrong 397B model configuration checksum')
    config = json.loads(raw)
    text = config.get('text_config', config)
    if (config.get('model_type') != 'qwen3_5_moe' or any(text.get(k) != v for k, v in GEOMETRY.items())):
        raise RuntimeError('Expected Qwen3.5-397B-A17B, not the stock small model')


def check_judge(bench):
    check_model(MODEL/'config.json', os.environ['BS8_CONFIG_SHA256'])
    config = Path(bench.__file__).with_name('bench.json')
    if (sha256(config.read_bytes()).hexdigest() != 'b72645ada30fb275da50cf1f0388b610610e04dc05f5197bdff7eee4a4c007f5'
            or bench.CFG['assets']['model'] != str(MODEL)
            or bench.SRV['served_model_name'] != 'Qwen/Qwen3.5-35B-A3B'
            or bench.CFG['reference'] != 'targets/reference'):
        raise RuntimeError('Expected original Qwen3.5 judge with stock asset alias')
    if (bench.CFG['world_size'], bench.CFG['audit']['max_gpus']) != (8, 8):
        raise RuntimeError('Wrong GPU count')
    recipe = bench.SRV['recipe_args']
    for option in ('--tp', '--ep'):
        if recipe.count(option) != 1 or str(recipe[recipe.index(option)+1]) != '8':
            raise RuntimeError('Wrong TP/EP topology')


def check_origins(directory, tree):
    files = [Path(line) for log in Path(directory).glob('*.paths') for line in log.read_text().splitlines()]
    expected = (Path(tree)/'python/sglang').resolve(strict=True)
    if not files or any(not file.is_relative_to(expected) for file in files):
        raise RuntimeError('Unobserved or mismatched SGLang module origins')
    if not all(expected/name in files for name in ('srt/models/qwen3_5.py', 'srt/models/qwen2_moe.py',
                                                   'srt/layers/quantization/unquant.py')):
        raise RuntimeError('Incomplete native framework witness')


@contextmanager
def checked_server(bench, tree, *args, **kwargs):
    # Server replaces PYTHONPATH after base_env. Append the fixed operator
    # and origin recorder only for its exact launch, not to the source tree.
    popen = bench.subprocess.Popen
    def launch(cmd, *a, **kw):
        if isinstance(cmd, list) and cmd[1:3] == ['-m', 'sglang.launch_server']:
            env = kw['env'].copy()
            if env['PYTHONPATH'] != str(Path(tree)/'python'):
                raise RuntimeError('Wrong framework search path')
            env['PYTHONPATH'] += os.pathsep+'/operators'
            env['BS8_SERVER_WITNESS'] = folder
            if os.environ.get('BS8_DEVICE_DIR'):
                env['BS8_DEVICE_DIR'] = os.environ['BS8_DEVICE_DIR']
            kw['env'] = env
        return popen(cmd, *a, **kw)
    with TemporaryDirectory() as folder, patch.dict(os.environ, BS8_SERVER_WITNESS=folder), \
            patch.object(bench.subprocess, 'Popen', launch):
        with bench.Server(tree, *args, **kwargs) as server:
            if server.status['status'] == 'ok':
                info = server.status['info']
                info = info.get('server_args', info)
                if ((info.get('tp_size'), info.get('ep_size')) != (8, 8)
                        or Path(info.get('model_path', '')) != MODEL):
                    raise RuntimeError('Unexpected running model path or topology')
                check_origins(folder, tree)
            yield server


def dry_cpu():
    import torch
    from bs8_pool_query import configured_pool, build_qwen_moe
    from sglang_decode import decode_events
    from sglang.srt.models import qwen2_moe
    from bs8_device import Replay
    check_model('/model/config.json', os.environ['BS8_CONFIG_SHA256'])
    if not Path(qwen2_moe.__file__).is_relative_to(Path('/tree/qwen35moe_bs8/sglang/python')):
        raise RuntimeError('Stock package shadowed the original seed on CPU')
    manifest = json.loads(Path('/tree/switches.json').read_text())
    with configured_pool('/model', manifest) as (cfg, _):
        model = build_qwen_moe(cfg.hf_config, 8).model
        if len(model.layers) != 60 or any(tuple(layer.mlp.gate.weight.shape) != (512, 4096)
                                          for layer in model.layers):
            raise RuntimeError('Wrong target model')
    print('BS8 CPU model and trace imports passed:', torch.__version__)


def dry_native():
    import inspect
    import requests
    from verify_bs8_native import B, configure, judge_stats
    configure()
    reference = Path(B.reference_tree())
    for tree in (reference, Path('/submission/qwen35moe_bs8/sglang')):
        for name in ('models/qwen3_5.py', 'models/qwen2_moe.py', 'layers/quantization/unquant.py'):
            if not (tree/'python/sglang/srt'/name).is_file():
                raise RuntimeError('Incomplete benchmark framework')
    if os.path.samefile(reference, '/submission/qwen35moe_bs8/sglang'):
        raise RuntimeError('Cannot use submission as stock reference')
    inspect.signature(getattr(judge_stats, os.environ['BS8_KL_METHOD'])).bind(Path('first'), Path('second'))
    if 'sitecustomize' not in __import__('sys').modules:
        raise RuntimeError('Missing benchmark startup observer')
    print('Pinned Qwen3.5 native judge/config and source preflight passed')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['cpu']:
        dry_cpu()
    elif sys.argv[1:] == ['native']:
        dry_native()
    else:
        raise ValueError('Select cpu or native preflight')
