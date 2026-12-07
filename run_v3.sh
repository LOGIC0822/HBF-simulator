#!/usr/bin/env bash
set -euo pipefail

source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
workspace=$(dirname "$source_root")
cosim=$(realpath -e "${HBF_COSIM_ROOT:-"$workspace/hbf-cosim-v3"}")
runtime=$cosim/artifacts/hbf-replay
archive=${V3_DEPENDENCY_ROOT:-/home/ms-admin/workspace1/yiming}
default_build=$runtime/build
if [[ -d $runtime/build-current ]]; then default_build=$runtime/build-current; fi

export HBF_WORKSPACE_ROOT=${HBF_WORKSPACE_ROOT:-"$workspace"}
export HBF_RESULTS_ROOT=${HBF_RESULTS_ROOT:-"$HBF_WORKSPACE_ROOT/results"}
export HBF_CHAIN_ROOT=${HBF_CHAIN_ROOT:-"$runtime/v3-chain-runtime"}
export HBF_READ_ACCURACY_ROOT=${HBF_READ_ACCURACY_ROOT:-"$archive/v3-read-accuracy-20261203"}
export HBF_VERIFICATION_ROOT=${HBF_VERIFICATION_ROOT:-"$archive/hbf-cosim-v3-latest/verification"}
export HBF_BUILD_DIR=${HBF_BUILD_DIR:-"$default_build"}
python=${HBF_PYTHON:-python3}

case ${1:-help} in
    prepare)
        if (( $# > 2 )); then
            printf 'Usage: %s prepare [ARCHIVED_CHAIN]\n' "$0" >&2
            exit 2
        fi
        shift
        exec bash "$source_root/prepare_v3.sh" "${1:-"$archive/v3-chain-optimization-20261203"}" "$HBF_CHAIN_ROOT"
        ;;
    build)
        shift
        exec bash "$source_root/build.sh" "$@"
        ;;
    replay)
        shift
        exec "$python" -B "$source_root/run.py" "$@"
        ;;
    score-prefix)
        shift
        exec "$python" -B "$source_root/score_prefix.py" "$@"
        ;;
    score-4k)
        shift
        exec "$python" -B "$source_root/score_4k_capture.py" "$@"
        ;;
    smoke)
        if (( $# != 1 )); then
            printf 'Usage: %s smoke\n' "$0" >&2
            exit 2
        fi
        bash "$source_root/build.sh" --probe
        mkdir -p "$HBF_RESULTS_ROOT"
        output=$(mktemp -d "$HBF_RESULTS_ROOT/hbf-simulator-runtime.XXXXXX")
        printf 'Replay outputs: %s/replay\n' "$output"
        exec "$python" -B "$source_root/run.py" "$output/replay" \
            --length 2048 --modes coverage-profile --last-layer 0
        ;;
    sglang)
        shift
        for arg in "$@"; do
            case $arg in
                --worker|--worker=*|--gpu-source-root|--gpu-source-root=*)
                    printf 'Use HBF_BUILD_DIR and HBF_CHAIN_ROOT to select the paired worker and adapter.\n' >&2
                    exit 2
                    ;;
            esac
        done
        "$python" -B "$source_root/worker_identity.py" check "$(realpath -e "$HBF_CHAIN_ROOT")" \
            "$(realpath -m "$HBF_BUILD_DIR")/hbf_qkv_replay"
        exec "$python" -B "$cosim/tools/sglang-simulator/scripts/run_hybrid_whitebox_qwen3.py" \
            --gpu-source-root "$HBF_CHAIN_ROOT" --worker "$HBF_BUILD_DIR/hbf_qkv_replay" "$@"
        ;;
    docker)
        shift
        if (( $# == 0 )); then
            printf 'Usage: %s docker OUTPUT [SGLang request options]\n' "$0" >&2
            exit 2
        fi
        output=$(realpath -m "$1")
        shift
        output_parent=$(dirname "$output")
        mkdir -p "$output_parent"
        image=${HBF_DOCKER_IMAGE:-lmsysorg/sglang@sha256:42194170546745092e74cd5f81ad32a7c6e944c7111fe7bf13588152277ff356}
        HBF_WORKSPACE_ROOT=$(realpath -m "$HBF_WORKSPACE_ROOT")
        HBF_RESULTS_ROOT=$(realpath -e "$HBF_RESULTS_ROOT")
        HBF_CHAIN_ROOT=$(realpath -e "$HBF_CHAIN_ROOT")
        HBF_BUILD_DIR=$(realpath -e "$HBF_BUILD_DIR")
        HBF_SYSTEMC_ROOT=$(realpath -e "${HBF_SYSTEMC_ROOT:-${SYSTEMC_ROOT:-"$HBF_RESULTS_ROOT/qwen3-attention-physical-l2-20261130/deps/systemc-install"}}")
        HBF_SDK_ROOT=$(realpath -e "${HBF_SDK_ROOT:-"$HBF_WORKSPACE_ROOT/sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830"}")
        export HBF_SYSTEMC_ROOT HBF_SDK_ROOT
        export HBF_COSIM_ROOT=$cosim
        venv=$(realpath -e "${HBF_DOCKER_VENV:-"$HBF_RESULTS_ROOT/hbf-hybrid-read-implementation-20261124/docker-pcie-r01/venv"}")
        model=$(realpath -e "${HBF_MODEL_DIR:-/home/ms-admin/data/models/Qwen3-8B}")
        elftools=$(realpath -e "${HBF_ELFTOOLS_DIR:-/usr/local/lib/python3.10/dist-packages/elftools}")

        mounts=()
        mounted=("$workspace")
        if [[ $output_parent != "$workspace" ]]; then
            mounts+=(--mount "type=bind,source=$workspace,target=$workspace,readonly")
        fi
        mounts+=(--mount "type=bind,source=$output_parent,target=$output_parent")
        mount_readonly() {
            local path=$1 existing
            for existing in "${mounted[@]}"; do
                if [[ $path == "$existing" || $path == "$existing/"* ]]; then return; fi
            done
            mounts+=(--mount "type=bind,source=$path,target=$path,readonly")
            mounted+=("$path")
        }
        for path in "$cosim" "$HBF_RESULTS_ROOT" "$HBF_CHAIN_ROOT" "$HBF_BUILD_DIR" \
            "$HBF_SYSTEMC_ROOT" "$HBF_SDK_ROOT"; do
            mount_readonly "$path"
        done
        allocator=$("$python" -B "$source_root/worker_identity.py" allocator "$HBF_CHAIN_ROOT" \
            "$HBF_BUILD_DIR/hbf_qkv_replay")
        if [[ -n $allocator ]]; then
            mount_readonly "$allocator"
            soname=$(readelf -d "$allocator" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')
            if [[ -n $soname && $soname != "$(basename "$allocator")" ]]; then
                mounts+=(--mount "type=bind,source=$allocator,target=$(dirname "$allocator")/$soname,readonly")
            fi
        fi
        if [[ -n ${V3_HBM_TOPOLOGY:-} ]]; then
            V3_HBM_TOPOLOGY=$(realpath -e -- "$V3_HBM_TOPOLOGY")
            mount_readonly "$V3_HBM_TOPOLOGY"
        fi

        options=()
        while (( $# )); do
            key=${1%%=*}
            case $key in
                --model|--output|--worker|--gpu-source-root)
                    printf 'Docker manages the model, output and paired worker paths. Unexpected option: %s\n' "$key" >&2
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
                        trace_paths=$(PYTHONPATH="$HBF_CHAIN_ROOT" "$python" -B - "$value" <<'PY'
import sys
from pathlib import Path
from gpu_simulator.references import load, resolve_results_path

config = Path(sys.argv[1])
for path in load(config).get("attention_replay", {}).get("trace", {}).get("files", ()):
    print(resolve_results_path(path, config.parent))
PY
)
                        if [[ -n $trace_paths ]]; then
                            while IFS= read -r path; do
                                mount_readonly "$(realpath -e -- "$path")"
                            done <<< "$trace_paths"
                        fi
                    fi
                    ;;
                *) options+=("$1") ;;
            esac
            shift
        done
        exec docker run --rm --pull never --network none --shm-size=2g \
            --user "$(id -u):$(id -g)" --workdir "$workspace" \
            "${mounts[@]}" \
            --mount "type=bind,source=$venv,target=/venv,readonly" \
            --mount "type=bind,source=$model,target=/model,readonly" \
            --mount "type=bind,source=$elftools,target=/opt/host-pure/elftools,readonly" \
            -e HBF_PYTHON=/venv/bin/python -e HBF_CHAIN_ROOT -e HBF_BUILD_DIR \
            -e HBF_WORKSPACE_ROOT -e HBF_RESULTS_ROOT \
            -e HBF_SYSTEMC_ROOT -e HBF_SDK_ROOT -e HBF_COSIM_ROOT \
            -e V3_HBM_TOPOLOGY -e V3_HBM_CHANNEL_GROUPS -e V3_GPU_L2_WRITE_BACK -e V3_HBF_RECEIVER_TRACE \
            -e V3_L2_SLICE_MAPPING -e V3_L2_SLICE_MERGE_NS -e V3_L2_SLICE_RETURN \
            -e "PYTHONPATH=$cosim/tools/sglang-simulator/src:$cosim/python:/opt/host-pure" \
            -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
            --entrypoint /bin/bash "$image" "$source_root/run_v3.sh" sglang \
            --model /model --output "$output" "${options[@]}"
        ;;
    help|-h|--help)
        cat <<EOF
Usage: $0 prepare [ARCHIVED_CHAIN]
       $0 build [--probe|--tag-probe]
       $0 replay OUTPUT --length 2048 4096 --modes coverage-profile
       $0 score-prefix OUTPUT --length 2048 --case 2048 MODE DIRECTORY
       $0 score-4k OUTPUT --run MODE DIRECTORY --timeline-dir TIMELINE --counters-dir COUNTERS
       $0 smoke
       $0 sglang [SGLang request options]
       $0 docker OUTPUT [SGLang request options]
EOF
        ;;
    *)
        printf 'Unknown command: %s. Use --help.\n' "$1" >&2
        exit 2
        ;;
esac
