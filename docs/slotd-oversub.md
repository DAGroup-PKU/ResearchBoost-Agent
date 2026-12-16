# GPU Slot Scheduling & Oversubscription (`slotd` + Lease Broker)

[← Back to README](../README.md#how-to-run) · [How To Run](how-to-run.md)

Running one trial per host wastes GPUs while agents read code, think, or compile. `infra/` bundles two pure-Python (stdlib-only) tools to run isolated or oversubscribed trials on a multi-GPU Docker host:

- **`infra/slotd/`** — per-host GPU slot daemon (`slotd` + `slotctl`). Partitions the host by NUMA topology (`1/2/4/8` GPUs), pins CPUs/memory nodes, queues jobs, and audits GPU usage.
- **`infra/oversub/`** — dynamic GPU lease broker (`lease_broker.py`, `gpu_claim.py`, `oversub_run.py`). Shares one GPU slot across multiple concurrent Harbor trials: agents keep `CUDA_VISIBLE_DEVICES=""` while thinking/editing on disjoint CPU slices, and acquire an exclusive GPU lease automatically whenever `bench.py` (or `bootstrap.py`) runs. Final verification (`--final`) drains the entire slot before timing.

Prerequisites: Linux, Docker + NVIDIA Container Toolkit, Python ≥ 3.10, and `harbor==0.24.0`.

## 1. Install `slotd`

```bash
sudo bash infra/slotd/install.sh infra/slotd/config.example.json
slotctl slots
```

This installs `/opt/slotd`, links `/usr/local/bin/slotctl`, starts `slotd.service` (auto-detecting cgroup v1 vs. v2), and prints the discovered NUMA-aligned GPU slots (e.g. `g0-3`, `g4-7`, `g0-7`).

## 2. Run an isolated Harbor trial via `slotd`

Submit any single task through `slotd` so it gets dedicated GPUs, NUMA-pinned CPUs (`$SLOTD_COMPOSE`), and automatic queuing:

```bash
slotctl submit --name llava-run --gpus 2 --timing -- \
  bash -lc 'harbor run -p tasks -i llava --env-file researchboost.env \
    --extra-docker-compose "$SLOTD_COMPOSE" -a <agent> -m <model> -n 1'
```

## 3. Run an oversubscribed multi-trial pool (`slotd` + `oversub`)

Share a 4-GPU (or 8-GPU) slot across `--workers N` concurrent Harbor trials (each with its own CPU slice and scratch directory; `tasks/*` stays unmodified):

```bash
slotctl submit --name oversub-4g --gpus 4 -- \
  python3 infra/oversub/oversub_run.py \
    --tasks llava,yoco,nanochat,gaussian_splatting \
    --workers 2 \
    --env-file researchboost.env \
    -a <agent> -m <model>
```

Standalone without `slotd`: pass `--gpus 0,1,2,3` directly to `oversub_run.py`.

## 4. Borrow GPUs cleanly for ad-hoc tests

While an oversubscribed pool is running, you can run a high-priority command without killing active trials — `gpu-claim` waits for the current `bench.py` step to finish, grants exclusive GPUs, and releases them on exit:

```bash
python3 infra/oversub/gpu_claim.py run \
  --socket <run_dir>/sock/broker.sock \
  --gpus 4 --kind final -- <your command>
```

## 5. Common commands

```bash
slotctl slots                 # slot topology and live occupancy
slotctl ls                    # queued / running / finished jobs
slotctl logs <id> -f          # stream job output
slotctl cancel <id>           # cancel a job
python3 infra/oversub/gpu_claim.py status --socket <run_dir>/sock/broker.sock
```
