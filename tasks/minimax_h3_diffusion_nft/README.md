# minimax_h3_diffusion_nft

Harbor task for end-to-end optimization of **MiniMax-H3 33B T2VA rank-64 LoRA DiffusionNFT** online RL training on
8× MTT S5000 GPUs (MUSA `mp_31`).

## Upstream provenance

- **Model weights:** `MiniMax/MiniMax-H3` (public Hugging Face repository, 145 files verified by SHA-256).
- **Training stack (`reference_commit` `7f26c03e240047c8549959c889636879519748c8`):**
  - `verl`
  - `vllm-omni`
  - `verl-omni` (official recipe: `examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_t2va_lora_s5000.sh`)
- **Metric:** steady-state seconds per RL training iteration (`timing_s/step` averaged over steps 2–3 after 1 warmup
  step, excluding checkpoint I/O).

## Host assets (`$RESEARCHBOOST_ASSETS_ROOT/minimax_h3_diffusion_nft`)

Run `environment/asset-prep/prepare_minimax_h3_assets.sh` once on the host to provision:

- `models/MiniMax-H3/` — full `MiniMax/MiniMax-H3` weights (145 files, SHA-256 verified)
- `data/train.parquet` and `data/test.parquet` — pinned prompt fixtures
- `py_overlay/` — optional MUSA runtime compatibility overlay if needed by the base image
- `pack/` (optional) — precomputed preparation pack (`bench/records/ref_numerics.json`, `task/timing_ref.json`,
  `task/formulation.json`) built on the same GPU SKU

## Audit

Agents have internet access. The task statement forbids published optimized forks and write-ups (AI4AI-for-Anything
`Faster-*` and this benchmark's own leaderboard/blog); after a trial, search its agent logs for them
(`grep -r -i -E 'AI4AI-for-Anything|Faster-MiniMax-H3|ResearchBoost-Agent' <trial>/agent`) and void a trial that
accessed them.
