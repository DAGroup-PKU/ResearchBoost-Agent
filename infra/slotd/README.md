# `slotd` — NUMA-Aware Per-Host GPU Slot Scheduler

Full architecture and `oversub-v2` integration guide: **[`docs/slotd-oversub.md`](../../docs/slotd-oversub.md)**.

## Quick Start

```bash
# Install systemd service (`slotd.service`) and `slotctl` CLI
sudo bash infra/slotd/install.sh infra/slotd/config.example.json

# View auto-detected NUMA GPU/CPU/memory slots
slotctl slots
slotctl ls
```

Follow [Workflow B](../../docs/slotd-oversub.md#workflow-b--two-slotd-jobs-sharing-one-broker)
for shared jobs and [exclusive replay](../../docs/slotd-oversub.md#exclusive-replay) for final verification.
