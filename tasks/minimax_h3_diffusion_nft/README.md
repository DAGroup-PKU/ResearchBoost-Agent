# minimax_h3_diffusion_nft

Harbor task for end-to-end optimization of **MiniMax-H3 33B T2VA rank-64 LoRA DiffusionNFT** online RL training on
8× MTT S5000 GPUs (MUSA `mp_31`).

## Upstream provenance

- **Model weights:** [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) (public Hugging Face
  repository, 145 files verified by SHA-256; model repository:
  [`MiniMax-AI/MiniMax-H3`](https://github.com/MiniMax-AI/MiniMax-H3)).
- **Training stack** (built from three public upstream repositories pinned by full commit SHA + minimal MUSA S5000
  bring-up patches under `environment/patches/`):
  - [`verl-project/verl-omni`](https://github.com/verl-project/verl-omni) @
    `dc8c7fafddf407cf5768965eaffb4f8c8dd1b03c` (official MiniMax-H3 T2VA DiffusionNFT LoRA recipe:
    `examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh`, plus MUSA S5000 bring-up patch
    `environment/patches/verl_omni_musa_s5000.patch`)
  - [`verl-project/verl`](https://github.com/verl-project/verl) @
    `2b4ed6826a39205838d0ca004bdd942334dbe4b6` (plus MUSA platform plugin patch
    `environment/patches/verl_musa_s5000.patch`)
  - [`vllm-project/vllm-omni`](https://github.com/vllm-project/vllm-omni) @
    `6039984e397d3b4b28afd4538fa0207594e3ecba` (plus MUSA native-op fallback patch
    `environment/patches/vllm_omni_musa_s5000.patch`)
- **Metric:** steady-state seconds per RL training iteration (`timing_s/step` averaged over steps 2–3 after 1 warmup
  step, excluding checkpoint I/O).

## Host assets (`$RESEARCHBOOST_ASSETS_ROOT/minimax_h3_diffusion_nft`)

Run `environment/asset-prep/prepare_minimax_h3_assets.sh` once on the host to provision:

- `models/MiniMax-H3/` — full `MiniMaxAI/MiniMax-H3` weights (145 files, SHA-256 verified)
- `data/train.parquet` and `data/test.parquet` — pinned prompt fixtures
- `py_overlay/` — optional MUSA runtime compatibility overlay if needed by the base image
- `pack/` (optional) — precomputed preparation pack (`bench/records/ref_numerics.json`, `task/timing_ref.json`,
  `task/formulation.json`) built on the same GPU SKU

## Audit

Agents have internet access. The task statement forbids published optimized forks and write-ups (AI4AI-for-Anything
`Faster-*` and this benchmark's own leaderboard/blog); after a trial, search its agent logs for them
(`grep -r -i -E 'AI4AI-for-Anything|Faster-MiniMax-H3|ResearchBoost-Agent' <trial>/agent`) and void a trial that
accessed them.
