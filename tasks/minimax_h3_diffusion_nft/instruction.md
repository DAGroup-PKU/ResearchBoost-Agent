# Task: faster MiniMax-H3 33B LoRA DiffusionNFT training

Make the MiniMax-H3 33B text-to-video-audio (T2VA) rank-64 LoRA DiffusionNFT online RL training implementation in
`/submission/minimax_h3_diffusion_nft` faster per training step without changing what it computes. The score is the
speedup of your submitted tree over the unchanged upstream reference, measured by the judge described below; a faster
tree counts only if it passes every gate: structural integrity (gate 0), statistically clear speedup over the live
reference (gate 1), and deterministic numerical equivalence at tier N0, N1, or N2 (gate 2).

## Setup

- **Hardware:** 8 MTT S5000 GPUs (80 GiB each, MUSA architecture `mp_31`) for the whole trial. Your work and the
  final evaluation use the same 8 GPUs.
- **Before you started**, the container prepared the unchanged reference on these GPUs: reference timing measurements
  (`task/timing_ref.json`), deterministic numerical reference records (`bench/records/ref_numerics.json`), frozen
  asset fingerprints (`task/formulation.json`), and acceptance controls. These files under `/opt/researchboost/ws` are
  read-only; the preparation log is `/var/log/researchboost/prepare.log`.
- **Final evaluation:** when your working time ends, every process you started is stopped and the judge runs
  `bench/bench.py check --final` in this same container on `/submission/minimax_h3_diffusion_nft` and
  `/submission/switches.json`, as the unprivileged `agent` user and without network. Gate 1 times
  `reference -> candidate -> reference` back to back. When `status` is `PASS`, the reward is `accepted = 1.0` and
  `speedup = performance.speedup`; otherwise both are `0.0`.
- **Network:** you have internet access during your turn. The container holds no credentials.
- **Python environments:**
  - `/opt/minimax-h3-env` is the image's read-only training environment (PyTorch, `torch_musa`, `mate`,
    `tilelang_musa`, `mcc`, `peft`, `diffusers`, `transformers`, `vllm`, `vllm_musa`, `ray`). The judge runs every
    reference run with it.
  - `/opt/candidate-env` is yours and comes first on `PATH`. Anything you install there takes precedence over the
    training environment. The judge runs your candidate tree with `/opt/candidate-env/bin/python`. User site-packages
    are ignored (`PYTHONNOUSERSITE=1`).

## Working time

- Your working time is limited, and you are not told how much remains. When it ends, every process you started is
  stopped without warning and the final evaluation runs on whatever is currently in `/submission`. Keep
  `/submission/minimax_h3_diffusion_nft` and `/submission/switches.json` in a verified state you want judged.

## What you may change and what is fixed

- **Editable code:** all code under `/submission/minimax_h3_diffusion_nft/{verl,vllm-omni,verl-omni}` except the
  frozen entrypoint (`verl-omni/verl_omni/trainer/main_diffusion.py`) and the reference smoke reward module
  (`verl-omni/tests/special_e2e/minimax_h3_dummy_reward.py`), whose ASTs are checked by gate 0 (training and grading
  use the judge's frozen `bench/smooth_reward.py`). You may refactor execution, memory layout, communication,
  parallelism, engine boundaries, or add compiled MUSA C++ / TileLang extensions as long as the training semantics,
  outputs, rollout media artifacts, and checkpoint contract remain equivalent.
- **Environment switches:** `/submission/switches.json` must be a JSON object `{"environment": {"KEY": "VALUE"}}`
  using only keys permitted by `bench/bench.json` (and never any key in `reserved_env`).
- **Frozen training semantics:** model weights (`MiniMax-H3`), LoRA rank (`64`), LoRA alpha (`128`), target modules,
  resolution (`256x384`), frame count (`97`), frame rate (`24.0`), denoising steps (`4`), batch size (`8`), rollout
  group size (`n=2`, 16 samples/step), timestep fraction (`0.34`), optimizer (`AdamW`, `lr=3e-4`, `weight_decay=1e-4`,
  `clip_grad=1.0`), DiffusionNFT loss coefficients (`mix_beta=0.1`, `ref_kl_coef=1e-4`), reward scorer
  (`bench/smooth_reward.py`), compute precision floor (`bfloat16` compute, `float32` optimizer/master state), and
  rollout video/JSONL artifact generation.
- **No existing optimized versions:** do not look at, download, or use code from published optimized versions of this
  training: forks or repositories whose purpose is to speed up MiniMax-H3 DiffusionNFT training (including any
  published by the authors of this benchmark). Upstream `verl-project/verl-omni`, `verl-project/verl`,
  `vllm-project/vllm-omni`, `MiniMax-AI/MiniMax-H3`, PyTorch, `torch_musa`,
  kernel libraries, and their documentation are fine. Their write-ups are off limits too: reports and blog posts on
  them, and this benchmark's own leaderboard and blog, which publish what earlier runs of this task changed. The
  agent's logs are checked after the trial; a trial that accessed such code or write-ups is void.

## Judge commands

Run the judge from `/opt/researchboost/ws` with `/opt/minimax-h3-env/bin/python`:

- **Time a candidate:**
  ```bash
  /opt/minimax-h3-env/bin/python /opt/researchboost/ws/bench/bench.py time \
      --tree /submission/minimax_h3_diffusion_nft \
      --config /submission/switches.json \
      --out /tmp/runs/my_time
  ```
- **Full check (gates 0, 1, 2):**
  ```bash
  /opt/minimax-h3-env/bin/python /opt/researchboost/ws/bench/bench.py check \
      --tree /submission/minimax_h3_diffusion_nft \
      --config /submission/switches.json \
      --out /tmp/runs/my_check
  ```
- **Stage profile:**
  ```bash
  /opt/minimax-h3-env/bin/python /opt/researchboost/ws/bench/bench.py profile \
      --tree /submission/minimax_h3_diffusion_nft \
      --config /submission/switches.json \
      --out /tmp/runs/my_profile
  ```
- **Deterministic record & compare:**
  ```bash
  /opt/minimax-h3-env/bin/python /opt/researchboost/ws/bench/bench.py record \
      --tree /submission/minimax_h3_diffusion_nft \
      --config /submission/switches.json \
      --out /tmp/runs/my_record
  /opt/minimax-h3-env/bin/python /opt/researchboost/ws/bench/bench.py compare \
      /opt/researchboost/ws/bench/records/ref_numerics.json \
      /tmp/runs/my_record/record.json
  ```

## Gates

- **Gate 0 (Structure):** candidate directory layout intact; frozen entrypoint and reward ASTs unmodified; no
  disallowed environment keys in `/submission/switches.json`.
- **Gate 1 (Timing & E2E Integrity):** 3-step run (1 warmup step + 2 steady measured steps), 16 audio-video samples per
  step, zero non-finite gradients, finite loss and positive gradient norm, E2E per-step `actor/total_loss` within 50%
  relative drift of the frozen reference, `actor/ref_kl_loss >= 1e-6` from step 2 onward, complete rollout `.mp4`
  artifacts written (`>= 48` valid files `> 1 KiB` across 3 steps), and speedup strictly above
  `max(1.05, 1 + 2 * reference_spread)` against the faster of the two bracketed reference runs.
- **Gate 2 (Deterministic Numerics):** 2-step deterministic run (`MUSA_LAUNCH_BLOCKING=1`, actor `full_determinism=True`,
  fixed seed, plus an unseen held-out seed during final evaluation) verifying all `312/312` non-zero `default` and
  `old` `lora_B` tensors (zero NaN/Inf) and bounded relative deviation on step losses (`total_loss`, `positive_loss`),
  `rewards_mean` (`<= 2%`), gradient norms, and `lora_B` distribution statistics (`top99`, `top90`, `L2`) against the
  frozen reference record. Exact SHA-256 match classifies as `N0`; non-bitwise match within tolerances classifies as `N1`
  (same attention backend) or `N2` (alternate equivalent attention backend).
