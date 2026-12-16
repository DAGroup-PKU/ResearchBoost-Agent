# Optional hardware preparation packs (`ws2/`).
# After extracting a full bootstrap workspace (`ready.json` with `mode == "full"` and
# `controls_all_ok == true`), build with:
#   python3 scripts/make_prep_pack.py --workspace <ws_dir> --image <image_tag> --log <prepare.log>
# and mount under `$RESEARCHBOOST_ASSETS_ROOT/anyflow2_h3_t2va/pack` or `/opt/researchboost/prep-pack:ro`.
