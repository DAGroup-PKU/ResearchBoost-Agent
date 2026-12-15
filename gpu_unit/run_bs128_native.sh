#!/usr/bin/env bash
# Run within an exclusive eight-GPU allocation on each original benchmark host.
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd)
py=${BS128_PYTHON:-python3.12}
umask 022
rank=${1:?missing node rank}
mode=${2:?missing candidate mode}
operation=${3:-judge-and-capture}
case "$operation" in judge-and-capture|judge-only|capture-only|aligned-capture|layer0-capture|gdn-detail) ;; *) exit 2 ;; esac
case "$rank:$mode" in [01]:frozen|[01]:tp16|[01]:dp2|[01]:dp2-prefill) ;; *) exit 2 ;; esac
if [[ $mode == dp2-prefill && $operation != judge-only && $operation != aligned-capture && $operation != layer0-capture && $operation != gdn-detail ]]; then exit 2; fi
k=${WORKLOAD_ROOT:-/path/to/workloads}
pool=${MODEL_ROOT:-/path/to/models}
image=${BS128_NATIVE_IMAGE:-registry.example.internal/rbb/qwen35moe_bs8-main@sha256:b727fef771bf77a7a69ebfb5978b22569540522b48b7f9519c19169bbae8ca0a}
prompts=${BS128_PROMPTS:-$k/transfer-law/bs128/prompts_visible_bs128.json}
judge=${BS128_JUDGE:-$root/bench_bs128_397b_ep16.py}
run="$root/$mode"
config="/control/$mode/switches.json"
frozen=''
if [[ $mode == frozen ]]; then
    [[ $operation == judge-only ]]
    run=${BS128_RUN_DIR:?use a fresh absolute shared directory for both nodes}
    [[ $run == /* && ${BS128_TREE:?use absolute tree path} == /* ]]
    frozen=${BS128_TREE_SHA256:?supply the CPU tree digest}
    prompts=${BS128_WORKLOAD:?registered CPU workload bytes, absolute path}
    [[ $prompts == /* && $judge == /* && $frozen =~ ^[0-9a-f]{64}$ ]]
    config=/cand/switches.json
    # Rank 0 owns creation. Never accept old results, reference files or sync flags.
    if [[ $rank == 0 ]]; then
        mkdir -m 700 "$run"
        mkdir "$run/out" "$run/out/ref" "$run/sync"
        touch "$run/created"
    else
        for ((i=0; i<300; ++i)); do [[ -f $run/created ]] && break; sleep 1; done
        test -f "$run/created"
    fi
else
    mkdir -p "$run/out/ref" "$run/sync"
fi
out="$run/out"
share=()
dp=1
opts=()
if [[ $mode == dp2* ]]; then
    dp=2
    test -s "$root/tp16/out/ref/ref_self_kl.json"
    share=(-v "$root/tp16/out/ref:/work/out/ref:ro")
    opts=(--skip-ref)
fi
scratch=$(mktemp -d "$pool/bs128_397b/mock-$mode-r$rank.XXXXXX")
candidate="$scratch/candidate"
mkdir -p "$scratch/tmp"
chmod 1777 "$scratch/tmp"
test -f "$pool/assets_397b/Qwen3.5-397B-A17B/VERIFIED"
test -s "$prompts" && test -s "$judge" || exit 2
control=$root
if [[ $mode == frozen ]]; then
    mkdir "$run/rank-$rank"
    control="$scratch/control"
    mkdir "$control"
    cp "$judge" "$control/bench_bs128_397b_ep16.py"
    cp "$root/verify_bs128_native.py" "$root/bs128_native_observer.py" "$control/"
    judge="$control/bench_bs128_397b_ep16.py"
    workload="$prompts"
    image=$(docker image inspect --format '{{.Id}}' "$image")
    if [[ -n ${BS128_IMAGE:-} ]]; then
        [[ $(docker image inspect --format '{{.Id}}' "$BS128_IMAGE") == "$image" ]]
    fi
    trace_args=()
    if [[ -n ${BS128_CPU_TRACE:-} ]]; then trace_args=(--cpu-trace "$BS128_CPU_TRACE"); fi
    dp=$("$py" "$root/../eval/bs128_frozen.py" "$BS128_TREE" --stage "$candidate" --sha256 "$frozen" \
        "${trace_args[@]}" \
        --workload "$prompts" --judge "$judge" --image "$image" \
        --model "$pool/assets_397b/Qwen3.5-397B-A17B/config.json" --receipt "$run/rank-$rank/inputs")
    cp "$run/rank-$rank/inputs" "$control/inputs.json"
    prompts="$scratch/prompts.json"
    # Both hosts read their own immutable local checkpoint. Commit the
    # execution transcript before startup, not when importing the results.
    if [[ -n ${BS128_CPU_TRACE:-} ]]; then
        "$py" "$root/../eval/bs128_evidence.py" bind "$BS128_CPU_TRACE" \
            "$pool/assets_397b/Qwen3.5-397B-A17B" > "$run/rank-$rank/binding"
    else
        # Direct native evaluation, not eligible for frozen CPU evidence reuse.
        echo '{}' > "$run/rank-$rank/binding"
    fi
    (cd "$control" && sha256sum *.py) > "$run/rank-$rank/control"
    touch "$run/rank-$rank/ready"
    other="$run/rank-$((1-rank))"
    for ((i=0; i<3600; ++i)); do [[ -f $other/ready ]] && break; sleep 1; done
    test -f "$other/ready"
    cmp "$run/rank-$rank/binding" "$other/binding"
    cmp "$run/rank-$rank/inputs" "$other/inputs"
    cmp "$run/rank-$rank/control" "$other/control"
    touch "$run/rank-$rank/accepted"
    for ((i=0; i<300; ++i)); do [[ -f $other/accepted ]] && break; sleep 1; done
    test -f "$other/accepted"
else
    mkdir -p "$candidate"
    # Archived baseline controls only.
    echo "8d30a0704a94d816b1402c2045664ff072cc63a6133e1cc333f18b967a2e54ac  $root/seed.tar" | sha256sum -c -
    tar -xf "$root/seed.tar" -C "$candidate"
fi
cn="tl-bs128-$mode-r$rank-${scratch##*.}"
trap 'docker stop -t 10 "$cn" >/dev/null 2>&1 || true' EXIT
docker run --rm --pull=never --name "$cn" --gpus all --network host --ipc host \
    --device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK \
    --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576 \
    -v "$pool/assets_397b:/opt/researchboost/assets:ro" -v "$candidate:/cand:ro" \
    -v "$prompts:/work/prompts_visible_bs128.json:ro" \
    -v "$control:/control:ro" -v "$scratch/tmp:/tmp" -v "$out:/work/out" "${share[@]}" \
    -e TL_FROZEN_SHA="$frozen" -e PYTHONDONTWRITEBYTECODE=1 \
    -e TL_OPERATION="$operation" -e TL_CONTROL_MODE="$mode" -e TL_NODE_RANK="$rank" -v "$run/sync:/sync" --entrypoint bash "$image" -ec '
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    case "${driver%%.*}" in 535|550|565|570|575) echo /usr/local/cuda/compat > /etc/ld.so.conf.d/000-cuda-compat.conf; ldconfig ;; esac
    if [[ $TL_OPERATION != capture-only && $TL_OPERATION != aligned-capture && $TL_OPERATION != layer0-capture && $TL_OPERATION != gdn-detail ]]; then
        /opt/sglang/bin/python3 /control/verify_bs128_native.py "$@"
    fi
    if [[ $TL_OPERATION != judge-only ]]; then
        args=()
        if [[ $TL_OPERATION == aligned-capture ]]; then args=(--aligned); fi
        if [[ $TL_OPERATION == layer0-capture ]]; then args=(--layer0); fi
        if [[ $TL_OPERATION == gdn-detail ]]; then args=(--detail); fi
        /opt/sglang/bin/python3 /control/capture_bs128_native.py "${args[@]}" "$TL_NODE_RANK" --mode "$TL_CONTROL_MODE"
    fi' -- \
    --judge /control/bench_bs128_397b_ep16.py --expected-dp "$dp" --node-rank "$rank" \
    --head-ip "${MASTER_ADDR:-10.0.0.1}" --dist-port 29730 --http-port 30730 \
    --cand-config "$config" --sync-dir /sync --out /work/out --gate3 "${opts[@]}"
if [[ $mode == frozen ]]; then
    "$py" "$root/../eval/bs128_frozen.py" "$candidate" --verify-staged \
        --workload "$workload" --judge "$judge" --image "$image" \
        --model "$pool/assets_397b/Qwen3.5-397B-A17B/config.json" --receipt "$run/rank-$rank/inputs"
    (cd "$control" && sha256sum -c "$run/rank-$rank/control")
    cp "$run/rank-$rank/binding" "$out/binding-r$rank.json"
    cp "$run/rank-$rank/inputs" "$out/completed-r$rank.json"
fi
