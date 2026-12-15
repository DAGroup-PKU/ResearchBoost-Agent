"""Check BS8 image dependencies before running either benchmark phase."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from bs8_workloads import UNIT, local_image, native_image, native_run, seed_path
from bs8_split_replay import stage_adapter
from transfer_revision import tree_digest


def check(config, phase, cpu_image=None):
    seed = seed_path(config).resolve(strict=True)
    if tree_digest(seed) != config['seed_sha256']:
        raise RuntimeError('Wrong public seed')
    gpu = config['native']
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        if phase == 'native':
            native_run(native_image(config), gpu, [(seed, '/submission')], work,
                       ['/runner/bs8_preflight.py', 'native'])
        else:
            image = local_image(cpu_image or config['image'])
            stage_adapter(work)
            shutil.copyfile(UNIT/'bs8_preflight.py', work/'gpu_unit/bs8_preflight.py')
            work.chmod(0o755)
            model = Path(config['paths']['model_config']).resolve(strict=True)
            subprocess.run(['docker', 'run', '--rm', '--pull=never', '--network=none', '--read-only',
                            '--user=65534:65534', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                            '--memory=12g', '--tmpfs=/tmp:rw,nosuid,nodev,exec,size=1g',
                            '-e', 'HF_HUB_OFFLINE=1', '-e', 'HOME=/tmp', '-e', 'OMP_NUM_THREADS=1',
                            '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'BS8_CONFIG_SHA256='+gpu['config_sha256'],
                            '-e', 'PYTHONPATH=/tree/qwen35moe_bs8/sglang/python:/adapter/pkg',
                            '-e', 'LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:/opt/sglang/lib/python3.12/site-packages/torch/lib',
                            '-v', f'{seed}:/tree:ro', '-v', f'{work}:/adapter:ro', '-v', f'{model}:/model/config.json:ro',
                            '--entrypoint', '/opt/sglang/bin/python3', image,
                            '/adapter/gpu_unit/bs8_preflight.py', 'cpu'], check=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('cpu', 'native'))
    cli.add_argument('config', type=Path)
    cli.add_argument('--cpu-image')
    args = cli.parse_args()
    check(json.loads(args.config.read_text()), args.phase, args.cpu_image)
