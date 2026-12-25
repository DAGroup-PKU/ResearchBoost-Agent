"""Frozen MiniMax-H3 33B T2VA LoRA (rank=64) DiffusionNFT recipe for 8x MTT S5000.

Training semantics (model, LoRA rank/alpha/targets, resolution, frames, inference steps,
batch size, rollout.n, optimizer, lr, DiffusionNFT loss coefficients, seed, reward) are
strictly frozen here. Candidates may optimize code under `minimax_h3/{verl,vllm-omni,verl-omni}`
and system/parallelism switches via JSON config `{"environment": {"H3_*": ...}}`.
"""
from __future__ import annotations

import os
from pathlib import Path

ENTRY_MODULE = "verl_omni.trainer.main_diffusion"
ENTRY_FILE = "verl-omni/verl_omni/trainer/main_diffusion.py"
REWARD_FILE = "verl-omni/tests/special_e2e/minimax_h3_dummy_reward.py"

FROZEN_SEMANTICS = {
    "num_gpus": 8,
    "train_batch_size": 8,
    "mini_batch_size": 8,
    "rollout_n": 2,
    "lora_rank": 64,
    "lora_alpha": 128,
    "height": 256,
    "width": 384,
    "num_frames": 97,
    "frame_rate": 24.0,
    "infer_steps": 4,
    "max_prompt_length": 1024,
    "timestep_fraction": 0.34,
    "old_policy_update_interval": 1,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "clip_grad": 1.0,
    "mix_beta": 0.1,
    "ref_kl_coef": 0.0001,
    "adv_clip_max": 5.0,
    "clip_ratio": 1e-5,
    "true_cfg_scale": 1.0,
    "video_flow_shift": 12.0,
    "model_dtype": "bfloat16",
}


def _env_int(env: dict[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    return int(raw) if raw is not None and str(raw).strip() != "" else default


def _env_bool(env: dict[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_str(env: dict[str, str], key: str, default: str) -> str:
    raw = env.get(key)
    return str(raw).strip() if raw is not None and str(raw).strip() != "" else default


def build_hydra_args(
    *,
    tree: Path,
    model_root: str,
    train_parquet: str,
    test_parquet: str,
    out_dir: Path,
    total_steps: int,
    save_freq: int = 0,
    seed: int = 42,
    lr_scale: float = 1.0,
    switches: dict[str, str] | None = None,
    deterministic: bool = False,
) -> list[str]:
    fs = FROZEN_SEMANTICS
    sw = switches or {}
    num_gpus = fs["num_gpus"]
    fsdp_size = _env_int(sw, "H3_FSDP_SIZE", 8)
    actor_sp = _env_int(sw, "H3_ACTOR_SP", 1)
    rollout_tp = _env_int(sw, "H3_ROLLOUT_TP", 8)
    rollout_usp = _env_int(sw, "H3_ROLLOUT_USP", 1)
    rollout_ring = _env_int(sw, "H3_ROLLOUT_RING", 1)
    rollout_group = rollout_tp * rollout_usp * rollout_ring
    if rollout_group <= 0 or num_gpus % rollout_group != 0:
        raise ValueError(f"Invalid rollout parallel group {rollout_group} for {num_gpus} GPUs")
    if fsdp_size <= 0 or num_gpus % fsdp_size != 0:
        raise ValueError(f"Invalid H3_FSDP_SIZE={fsdp_size} for {num_gpus} GPUs")
    if actor_sp <= 0 or num_gpus % actor_sp != 0:
        raise ValueError(f"Invalid H3_ACTOR_SP={actor_sp} for {num_gpus} GPUs")

    text_encoder_tp = _env_int(sw, "H3_TEXT_ENCODER_TP", rollout_group)
    if text_encoder_tp <= 0 or rollout_group % text_encoder_tp != 0:
        raise ValueError(f"H3_TEXT_ENCODER_TP={text_encoder_tp} must divide rollout group {rollout_group}")

    micro_bs = _env_int(sw, "H3_MICRO_BATCH_PER_GPU", 1)
    if micro_bs <= 0 or micro_bs > 8:
        raise ValueError(f"Invalid H3_MICRO_BATCH_PER_GPU={micro_bs}")
    lp_micro_bs = _env_int(sw, "H3_LOG_PROB_MICRO_BATCH", micro_bs)
    param_offload = _env_bool(sw, "H3_PARAM_OFFLOAD", True)
    optim_offload = _env_bool(sw, "H3_OPTIMIZER_OFFLOAD", True)
    reshard = _env_bool(sw, "H3_RESHARD_AFTER_FORWARD", True)
    grad_ckpt = _env_bool(sw, "H3_GRAD_CHECKPOINTING", True)
    actor_attn = _env_str(sw, "H3_ACTOR_ATTN_BACKEND", "native")
    rollout_attn = _env_str(sw, "H3_ROLLOUT_ATTN_BACKEND", "TORCH_SDPA")
    layered_summon = _env_bool(sw, "H3_LAYERED_SUMMON", True)
    vae_tiling = _env_bool(sw, "H3_VAE_USE_TILING", False)
    vae_pp = _env_int(sw, "H3_VAE_PATCH_PARALLEL", 1)
    max_num_seqs = _env_int(sw, "H3_MAX_NUM_SEQS", 1)

    lr = fs["lr"] * float(lr_scale)
    dummy_reward = str((Path(__file__).resolve().parent / "smooth_reward.py").resolve())

    args = [
        f"hydra.run.dir={out_dir}/hydra",
        "hydra.output_subdir=null",
        "trainer.use_v1=false",
        "trainer.device=musa",
        f"+ray_kwargs.ray_init.num_gpus={num_gpus}",
        "+ray_kwargs.ray_init.num_cpus=64",
        f"data.train_files={train_parquet}",
        f"data.val_files={test_parquet}",
        f"data.train_batch_size={fs['train_batch_size']}",
        "data.val_max_samples=2",
        f"data.max_prompt_length={fs['max_prompt_length']}",
        "data.truncation=error",
        f"data.seed={int(seed)}",
        "algorithm.trainer_type=direct_preference",
        "algorithm.sample_source=online",
        f"algorithm.timestep_fraction={fs['timestep_fraction']}",
        "algorithm.old_policy_decay_schedule=delayed_linear_to_0_999",
        f"algorithm.old_policy_update_interval={fs['old_policy_update_interval']}",
        "algorithm.adv_mode=continuous",
        f"actor_rollout_ref.model.path={model_root}/FL2VA",
        f"actor_rollout_ref.model.config_path={model_root}/transformer",
        "+actor_rollout_ref.model.architecture=MiniMaxH3Pipeline",
        "actor_rollout_ref.model.algorithm=diffusion_nft",
        "actor_rollout_ref.model.model_type=diffusion_nft_model",
        f"actor_rollout_ref.model.attn_backend={actor_attn}",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={grad_ckpt}",
        f"actor_rollout_ref.model.lora_rank={fs['lora_rank']}",
        f"actor_rollout_ref.model.lora_alpha={fs['lora_alpha']}",
        'actor_rollout_ref.model.policy_state_adapters=["default","old"]',
        "actor_rollout_ref.model.target_modules=['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']",
        "actor_rollout_ref.model.fsdp_layer_prefixes=['transformer_blocks.','token_refiner.refiner_blocks.']",
        "+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[MiniMaxH3TransformerBlock,MiniMaxH3TokenRefinerBlock]",
        "actor_rollout_ref.actor.strategy=fsdp2",
        f"actor_rollout_ref.actor.optim.lr={lr:.12g}",
        f"actor_rollout_ref.actor.optim.weight_decay={fs['weight_decay']}",
        "actor_rollout_ref.actor.optim.betas=[0.9,0.999]",
        "actor_rollout_ref.actor.optim.override_optimizer_config={eps: 1e-8}",
        f"actor_rollout_ref.actor.optim.clip_grad={fs['clip_grad']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={fs['mini_batch_size']}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro_bs}",
        "actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_nft",
        f"actor_rollout_ref.actor.diffusion_loss.clip_ratio={fs['clip_ratio']}",
        f"actor_rollout_ref.actor.diffusion_loss.mix_beta={fs['mix_beta']}",
        f"actor_rollout_ref.actor.diffusion_loss.ref_kl_coef={fs['ref_kl_coef']}",
        f"actor_rollout_ref.actor.diffusion_loss.adv_clip_max={fs['adv_clip_max']}",
        "actor_rollout_ref.actor.use_kl_loss=False",
        f"actor_rollout_ref.actor.fsdp_config.model_dtype={fs['model_dtype']}",
        f"actor_rollout_ref.actor.fsdp_config.fsdp_size={fsdp_size}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={param_offload}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={optim_offload}",
        f"actor_rollout_ref.actor.fsdp_config.reshard_after_forward={reshard}",
        f"actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size={actor_sp}",
        f"actor_rollout_ref.actor.data_loader_seed={int(seed)}",
        f"actor_rollout_ref.actor.fsdp_config.seed={int(seed)}",
        f"actor_rollout_ref.actor.fsdp_config.full_determinism={bool(deterministic)}",
        "actor_rollout_ref.rollout.name=vllm_omni",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True",
        f"actor_rollout_ref.rollout.max_num_seqs={max_num_seqs}",
        f"actor_rollout_ref.rollout.rollout_attn_backend={rollout_attn}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={rollout_tp}",
        f"actor_rollout_ref.rollout.text_encoder_tp_size={text_encoder_tp}",
        f"actor_rollout_ref.rollout.ulysses_degree={rollout_usp}",
        f"actor_rollout_ref.rollout.ring_degree={rollout_ring}",
        f"actor_rollout_ref.rollout.vae_patch_parallel_size={vae_pp}",
        f"actor_rollout_ref.rollout.vae_use_tiling={vae_tiling}",
        f"actor_rollout_ref.rollout.n={fs['rollout_n']}",
        f"actor_rollout_ref.rollout.seed={int(seed)}",
        f"actor_rollout_ref.rollout.agent.num_workers={num_gpus // rollout_group}",
        "actor_rollout_ref.rollout.agent.default_agent_loop=minimax_h3_diffusion_single_turn_agent",
        "actor_rollout_ref.rollout.load_format=safetensors",
        f"actor_rollout_ref.rollout.layered_summon={layered_summon}",
        "actor_rollout_ref.rollout.calculate_log_probs=False",
        "actor_rollout_ref.rollout.rollout_adapter=old",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={lp_micro_bs}",
        "actor_rollout_ref.rollout.pipeline.task=t2va",
        "actor_rollout_ref.rollout.pipeline.aspect_ratio=16:9",
        f"actor_rollout_ref.rollout.pipeline.height={fs['height']}",
        f"actor_rollout_ref.rollout.pipeline.width={fs['width']}",
        f"actor_rollout_ref.rollout.pipeline.num_frames={fs['num_frames']}",
        f"actor_rollout_ref.rollout.pipeline.frame_rate={fs['frame_rate']}",
        f"actor_rollout_ref.rollout.pipeline.num_inference_steps={fs['infer_steps']}",
        f"actor_rollout_ref.rollout.pipeline.true_cfg_scale={fs['true_cfg_scale']}",
        f"actor_rollout_ref.rollout.pipeline.max_sequence_length={fs['max_prompt_length']}",
        f"actor_rollout_ref.rollout.pipeline.video_flow_shift={fs['video_flow_shift']}",
        "+actor_rollout_ref.rollout.pipeline.output_type=pt",
        "actor_rollout_ref.rollout.val_kwargs.pipeline.task=t2va",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.height={fs['height']}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.width={fs['width']}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames={fs['num_frames']}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.frame_rate={fs['frame_rate']}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps={fs['infer_steps']}",
        f"actor_rollout_ref.rollout.val_kwargs.pipeline.true_cfg_scale={fs['true_cfg_scale']}",
        "+actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=pt",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={lp_micro_bs}",
        "reward.num_workers=1",
        "reward.reward_model.enable=False",
        f"reward.custom_reward_function.path={dummy_reward}",
        "reward.custom_reward_function.name=compute_score",
        'trainer.logger=["console"]',
        "trainer.project_name=rba_minimax_h3",
        "trainer.experiment_name=minimax_h3_t2va_lora_s5000",
        f"trainer.default_local_dir={out_dir}/checkpoints",
        f"trainer.validation_data_dir={out_dir}/validation_data",
        f"trainer.rollout_data_dir={out_dir}/rollout_data",
        "trainer.val_before_train=False",
        f"trainer.n_gpus_per_node={num_gpus}",
        "trainer.nnodes=1",
        f"trainer.save_freq={int(save_freq)}",
        "trainer.test_freq=0",
        "trainer.total_epochs=10",
        f"trainer.total_training_steps={int(total_steps)}",
    ]
    return args


def build_runtime_env(
    tree: Path,
    cache_dir: Path,
    switches: dict[str, str] | None = None,
    deterministic: bool = False,
) -> dict[str, str]:
    sw = switches or {}
    assets = os.environ.get("ASSETS", "/opt/researchboost/assets")
    py_paths = []
    overlay = Path(assets) / "py_overlay"
    if overlay.is_dir():
        py_paths.append(str(overlay))
    py_paths.extend([
        str((tree / "verl").resolve()),
        str((tree / "vllm-omni").resolve()),
        str((tree / "verl-omni").resolve()),
    ])
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": ":".join(py_paths),
        "VERL_PLATFORM": "moore",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": _env_str(sw, "OMP_NUM_THREADS", "1"),
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "RAYON_NUM_THREADS": "1",
        "TORCH_COMPILE_DISABLE": "1",
        "PYTORCH_MUSA_ALLOC_CONF": _env_str(sw, "PYTORCH_MUSA_ALLOC_CONF", "expandable_segments:True"),
        "MUSA_LAUNCH_BLOCKING": "1" if deterministic else "0",
        "RAY_AUTH_MODE": "disabled",
        "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES": "1",
        "WANDB_MODE": "disabled",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_USE_V1": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "TMPDIR": str(cache_dir / "tmp"),
        "XDG_CACHE_HOME": str(cache_dir / "xdg"),
        "TORCH_EXTENSIONS_DIR": str(cache_dir / "torch_ext"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_dir / "inductor"),
        "TILELANG_CACHE_DIR": str(cache_dir / "tilelang"),
    })
    for k in ("MCCL_ALGO", "MCCL_PROTO", "MCCL_BUFFSIZE", "MCCL_NTHREADS"):
        if k in sw and str(sw[k]).strip():
            env[k] = str(sw[k]).strip()
    if deterministic:
        # Keep MUSA_LAUNCH_BLOCKING=1 + fixed seed=42 without Triton-only VLLM_BATCH_INVARIANT
        env["PYTHONHASHSEED"] = "42"
    return env
