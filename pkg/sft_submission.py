"""Read framework dispatch settings from the native training submission."""
import argparse
import json
import os
from pathlib import Path


def apply_slime_environment():
    path = os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES")
    if not path:
        return
    environment = json.loads(Path(path).read_text())["environment"]
    flags = {k: v for k, v in environment.items() if k.startswith("SLIME_")}
    if not all(isinstance(v, str) for v in flags.values()):
        raise ValueError("Expected string values for Slime environment settings")
    for key in tuple(os.environ):
        if key.startswith("SLIME_") and key not in flags:
            del os.environ[key]
    os.environ.update(flags)


def omp_num_threads():
    path = os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES")
    if not path:
        return 1
    environment = json.loads(Path(path).read_text())["environment"]
    raw = environment.get("OMP_NUM_THREADS")
    if raw is None:
        return 1
    if not isinstance(raw, str) or not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"Invalid OMP_NUM_THREADS setting: {raw!r}")
    return int(raw)


def dispatch_settings():
    path = os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES")
    args = json.loads(Path(path).read_text())["train_args"] if path else []
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--moe-flex-dispatcher-num-sms", type=int, default=20)
    parser.add_argument("--decoder-first-pipeline-num-layers", type=int)
    parser.add_argument("--decoder-last-pipeline-num-layers", type=int)
    parser.add_argument("--num-layers-per-virtual-pipeline-stage", type=int)
    parser.add_argument("--no-overlap-p2p-communication", dest="overlap_p2p_comm", action="store_false", default=True)
    parser.add_argument("--cp-comm-type", nargs="+", default=["p2p"])
    parser.add_argument("--recompute-granularity", choices=("selective", "full"))
    parser.add_argument("--recompute-method", choices=("uniform", "block"))
    parser.add_argument("--recompute-num-layers", type=int)
    parser.add_argument("--recompute-modules", nargs="+")
    parser.add_argument("--overlap-grad-reduce", action="store_true")
    parser.add_argument("--overlap-param-gather", action="store_true")
    parser.add_argument("--grad-reduce-in-bf16", action="store_true")
    parser.add_argument("--main-grads-dtype", default="fp32")
    parser.add_argument("--log-probs-chunk-size", type=int, default=-1)
    parser.add_argument("--calculate-per-token-loss", action="store_true")
    parser.add_argument("--optimizer", default="adam")
    parser.add_argument("--optimizer-cpu-offload", action="store_true")
    parser.add_argument("--overlap-cpu-optimizer-d2h-h2d", action="store_true")
    parser.add_argument("--use-precision-aware-optimizer", action="store_true")
    parser.add_argument("--optimizer-offload-fraction", type=float, default=1.0)
    parser.add_argument("--no-pin-cpu-grads", dest="pin_cpu_grads", action="store_false")
    parser.add_argument("--no-pin-cpu-params", dest="pin_cpu_params", action="store_false")
    parser.add_argument("--recompute-loss-function", action="store_true")
    if path:
        # The native 16-GPU launcher puts these defaults before candidate arguments.
        args = ["--recompute-granularity", "full", "--recompute-method", "uniform",
                "--recompute-num-layers", "1", "--log-probs-chunk-size", "1024",
                "--calculate-per-token-loss", "--optimizer-cpu-offload",
                "--overlap-cpu-optimizer-d2h-h2d", *args]
    settings, _ = parser.parse_known_args(args)
    if settings.recompute_granularity == "selective":
        # Slime clears the base launcher's full-checkpoint settings before validation.
        settings.recompute_method = settings.recompute_num_layers = None
    if settings.recompute_granularity == "full" and settings.recompute_num_layers < 1:
        raise ValueError("Full activation recomputation needs a positive layer count")
    return settings


def ddp_settings(diagnostic_overlap=False):
    if not os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES"):
        return diagnostic_overlap, diagnostic_overlap, not diagnostic_overlap
    settings = dispatch_settings()
    # The launcher passes --accumulate-allreduce-grads-in-fp32. Megatron
    # validates main_grads_dtype before applying the BF16 reduction override.
    if settings.main_grads_dtype != "fp32":
        raise ValueError("Native BF16 launch with FP32 accumulation requires FP32 main-grads-dtype")
    if settings.overlap_param_gather and not settings.overlap_grad_reduce:
        raise ValueError("Megatron parameter gather overlap requires gradient reduction overlap")
    return settings.overlap_grad_reduce, settings.overlap_param_gather, not settings.grad_reduce_in_bf16


def cp_communication(layers):
    modes = dispatch_settings().cp_comm_type
    if len(modes) not in (1, layers):
        raise ValueError("Expected one context-parallel mode or one per transformer layer")
    if any(mode not in ("all_gather", "p2p") for mode in modes):
        raise ValueError("Context-parallel mode has no CPU implementation")
    return modes[0] if len(modes) == 1 else modes


def recomputation(default_modules=None):
    if not os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES"):
        return ("selective" if default_modules else None), default_modules
    settings = dispatch_settings()
    return settings.recompute_granularity, settings.recompute_modules


def virtual_pipeline_size(settings=None, *, num_layers=48, pp_size=2):
    if settings is None:
        if not os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES"):
            return None
        settings = dispatch_settings()
    per_vp = getattr(settings, "num_layers_per_virtual_pipeline_stage", None)
    if per_vp is None:
        return None
    if (getattr(settings, "decoder_first_pipeline_num_layers", None) is not None
            or getattr(settings, "decoder_last_pipeline_num_layers", None) is not None):
        raise ValueError("Virtual pipeline stage size cannot be combined with uneven PP layer counts")
    if per_vp < 1 or num_layers % pp_size != 0:
        raise ValueError("Invalid virtual pipeline stage layer count")
    per_pp = num_layers // pp_size
    if per_pp % per_vp != 0:
        raise ValueError("Layers per pipeline stage must be divisible by virtual pipeline stage layers")
    vpp = per_pp // per_vp
    if vpp == 1:
        return None
    if not getattr(settings, "overlap_p2p_comm", True) and pp_size <= 2:
        raise ValueError("Interleaved schedule with PP<=2 requires overlap_p2p_comm")
    return vpp
