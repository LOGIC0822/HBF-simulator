#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
python=${HBF_PYTHON:-python3}
command=${1:-help}
if (( $# )); then shift; fi
case "$command" in
    build)
        exec bash "$repo/build.sh" "$@"
        ;;
    prepare-hisim)
        exec bash "$repo/hisim/prepare.sh" "$@"
        ;;
    hisim|docker)
        ;;
    help|-h|--help)
        cat <<EOF
Usage: $0 build [BUILD_OPTION]
       $0 prepare-hisim HISIM_CHECKOUT
       $0 hisim --model MODEL --output OUTPUT --captured-workload CAPTURE [REQUEST_OPTIONS]
       $0 docker OUTPUT --captured-workload CAPTURE [REQUEST_OPTIONS]
EOF
        exit
        ;;
    *)
        printf 'Unknown v4 command %s. Use --help.\n' "$command" >&2
        exit 2
        ;;
esac

HBF_HISIM_ROOT=$(realpath -e "${HBF_HISIM_ROOT:?Set HBF_HISIM_ROOT to the patched hisim checkout}")
HBF_REPLAY_INPUT_ROOT=$(realpath -e "${HBF_REPLAY_INPUT_ROOT:?Set HBF_REPLAY_INPUT_ROOT to the replay input bundle}")
HBF_SDK_ROOT=$(realpath -e "${HBF_SDK_ROOT:?Set HBF_SDK_ROOT to the SSN HBF SDK installation}")
HBF_SYSTEMC_ROOT=$(realpath -e "${HBF_SYSTEMC_ROOT:-${SYSTEMC_ROOT:?Set HBF_SYSTEMC_ROOT to the SystemC installation}}")
HBF_CHAIN_ROOT=$(realpath -e "${HBF_CHAIN_ROOT:-"$repo/runtime"}")
HBF_BUILD_DIR=$(realpath -e "${HBF_BUILD_DIR:-"$repo/build"}")
export HBF_HISIM_ROOT HBF_REPLAY_INPUT_ROOT HBF_SDK_ROOT HBF_SYSTEMC_ROOT HBF_CHAIN_ROOT HBF_BUILD_DIR
worker=$HBF_BUILD_DIR/hbf_qkv_replay
runner=$HBF_HISIM_ROOT/tools/sglang-simulator/scripts/run_hybrid_whitebox_qwen3.py
if [[ ! -f $runner || ! -f $HBF_HISIM_ROOT/tools/sglang-simulator/src/sglang_simulator/time_predictor/hisim_v4.py ]]; then
    printf 'Apply the v4 patch using %s prepare-hisim %s.\n' "$0" "$HBF_HISIM_ROOT" >&2
    exit 2
fi

if [[ $command == hisim ]]; then
    for arg in "$@"; do
        case ${arg%%=*} in
            --worker|--gpu-source-root|--hybrid-v4-config)
                printf 'The v4 launcher manages the Worker, Python adapter and profile.\n' >&2
                exit 2
                ;;
        esac
    done
    "$python" -B "$repo/worker_identity.py" check "$HBF_CHAIN_ROOT" "$worker"
    export PYTHONPATH="$HBF_HISIM_ROOT/tools/sglang-simulator/src:$HBF_HISIM_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
    exec "$python" -B "$runner" --gpu-source-root "$HBF_CHAIN_ROOT" --worker "$worker" \
        --hybrid-v4-config "$repo/configs/v4" "$@"
fi

if (( $# < 1 )); then
    printf 'Usage: %s docker OUTPUT --captured-workload CAPTURE [REQUEST_OPTIONS]\n' "$0" >&2
    exit 2
fi
output=$(realpath -m "$1")
shift
if [[ -e $output ]]; then
    printf 'Output already exists: %s\n' "$output" >&2
    exit 2
fi
output_parent=$(dirname "$output")
mkdir -p "$output_parent"
model=$(realpath -e "${HBF_MODEL_DIR:?Set HBF_MODEL_DIR to a local Qwen3-8B model directory}")
venv=$(realpath -e "${HBF_DOCKER_VENV:?Set HBF_DOCKER_VENV to a Python virtual environment compatible with the Docker image}")
image=${HBF_DOCKER_IMAGE:-lmsysorg/sglang@sha256:42194170546745092e74cd5f81ad32a7c6e944c7111fe7bf13588152277ff356}

mounts=()
readonly_paths=()
mount_readonly() {
    local path=$1 prior
    for prior in "${readonly_paths[@]}"; do
        if [[ $path == "$prior" || $path == "$prior/"* ]]; then return; fi
    done
    mounts+=(--mount "type=bind,source=$path,target=$path,readonly")
    readonly_paths+=("$path")
}
for path in "$repo" "$HBF_HISIM_ROOT" "$HBF_REPLAY_INPUT_ROOT" "$HBF_SDK_ROOT" "$HBF_SYSTEMC_ROOT" "$HBF_CHAIN_ROOT" "$HBF_BUILD_DIR"; do
    mount_readonly "$path"
done
allocator=$("$python" -B "$repo/worker_identity.py" allocator "$HBF_CHAIN_ROOT" "$worker")
if [[ -n $allocator ]]; then
    mount_readonly "$allocator"
    soname=$(readelf -d "$allocator" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')
    if [[ -n $soname && $soname != "$(basename "$allocator")" ]]; then
        mounts+=(--mount "type=bind,source=$allocator,target=$(dirname "$allocator")/$soname,readonly")
    fi
fi
options=()
while (( $# )); do
    key=${1%%=*}
    case "$key" in
        --model|--output|--worker|--gpu-source-root|--hybrid-v4-config)
            printf 'Docker manages this option: %s\n' "$key" >&2
            exit 2
            ;;
        --captured-workload|--attention-calibration|--read-options|--prompt-json)
            if [[ $1 == *=* ]]; then
                value=${1#*=}
            elif (( $# >= 2 )); then
                shift
                value=$1
            else
                printf 'Missing value for %s\n' "$key" >&2
                exit 2
            fi
            value=$(realpath -e -- "$value")
            mount_readonly "$value"
            options+=("$key" "$value")
            if [[ $key == --read-options ]]; then
                trace_paths=$("$python" -B - "$value" <<'PY'
import json
from pathlib import Path
import sys

config = Path(sys.argv[1])
for path in json.loads(config.read_text()).get("attention_replay", {}).get("trace", {}).get("files", ()):
    print((config.parent / path).resolve(strict=True))
PY
)
                if [[ -n $trace_paths ]]; then
                    while IFS= read -r path; do mount_readonly "$path"; done <<< "$trace_paths"
                fi
            fi
            ;;
        *)
            options+=("$1")
            ;;
    esac
    shift
done

python_support=()
if [[ -n ${HBF_ELFTOOLS_DIR:-} ]]; then
    elftools=$(realpath -e "$HBF_ELFTOOLS_DIR")
    python_support+=(--mount "type=bind,source=$elftools,target=/opt/host-pure/elftools,readonly" -e PYTHONPATH=/opt/host-pure)
fi
exec docker run --rm --pull never --network none --shm-size=2g \
    --user "$(id -u):$(id -g)" --workdir "$repo" \
    "${mounts[@]}" "${python_support[@]}" \
    --mount "type=bind,source=$output_parent,target=$output_parent" \
    --mount "type=bind,source=$model,target=/model,readonly" \
    --mount "type=bind,source=$venv,target=/venv,readonly" \
    -e HBF_PYTHON=/venv/bin/python -e HBF_HISIM_ROOT -e HBF_REPLAY_INPUT_ROOT -e HBF_SDK_ROOT \
    -e HBF_SYSTEMC_ROOT -e HBF_CHAIN_ROOT -e HBF_BUILD_DIR \
    -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint /bin/bash "$image" "$repo/run_v4.sh" hisim \
    --model /model --output "$output" "${options[@]}"
