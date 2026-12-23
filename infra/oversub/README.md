# `oversub-v2` — Task-Transparent GPU Lease Broker & CUDA/NVML Shim (v2.3)

Full architecture, wire protocol, and deployment recipes: **[`docs/slotd-oversub.md`](../../docs/slotd-oversub.md)**.

## Quick Start

```bash
# 1. Build libcuda.so.1, libnvidia-ml.so.1, and liboversub_flock.so shims
make -C infra/oversub/shim

# 2. Run 2 concurrent RBA trials sharing 4 physical GPUs (zero changes to tasks/*)
python3 infra/oversub/oversub_run.py \
  --work-dir ./jobs-oversub --gpus 0,1,2,3 \
  --tasks bagel_sft,slime_grpo \
  --workers 2 \
  --env-file researchboost.env \
  --secrets-env-file keys.env \
  -a agents.codex_npm:CodexNpm -m openai/gpt-5.4 \
  -- --ak version=0.162.1 --ak reasoning_effort=high

# 3. In a second terminal, while the pool is running, inspect a running broker or borrow GPUs explicitly for an ad-hoc command
python3 infra/oversub/gpu_claim.py status --socket ./jobs-oversub/sock/broker.sock
python3 infra/oversub/gpu_claim.py run    --socket ./jobs-oversub/sock/broker.sock --gpus 1 --kind eval -- nvidia-smi -L
```

See **[`docs/slotd-oversub.md`](../../docs/slotd-oversub.md)** for persistent per-NUMA-half `lease_broker_v2.py` + `slotd` (`--oversub`) setup, custom Docker/Kubernetes integration, 1s monotonic GPU-wait pause credit (`|P_api ∪ C_intervals|`), and HTTP/SESSION UDS endpoints.
