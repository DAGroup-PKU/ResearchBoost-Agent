# Preparation Packs (`researchboost/lingbot_video_moe`)

Generate a reusable hardware-specific prep-pack after a full `bootstrap.py` run + all acceptance controls pass using `scripts/make_prep_pack.py`:

```bash
python3 scripts/make_prep_pack.py \
  --workspace /tmp/lingbot_prepared_ws \
  --image lingbot-video-moe:latest \
  --out var/assets/lingbot_video_moe/pack/ws2 \
  --log /tmp/lingbot_prepare.log \
  --note "NVH100 2x H100 PCIe (GPUs 0,1)"
```

`bootstrap.py` checks `$ASSETS/pack/ws2` first, then `/opt/researchboost/prep-pack/ws2`. Set `RESEARCHBOOST_PREP_TRUST_PACK=1` to reuse the frozen `timing_ref.json` on the exact same GPU hardware and driver while still re-running `verify-inputs` and the independent reference `--skip-timing` check (`--n1` when `reference_bitwise_repeatable` is `false`).
