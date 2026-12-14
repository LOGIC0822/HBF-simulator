#!/bin/bash
# Start an isolated CPU-only hisim engine. No changes to the upstream checkout.
set -euo pipefail
repo=$(cd "$(dirname "$0")" && pwd -P)
his=$(realpath -e "${HBF_HISIM_ROOT:?set to the v4-prepared hisim checkout}")
out=$(realpath -m "${1:?Usage: run_v5_hisim.sh NEW_OUTPUT [options]}")
shift
[[ ! -e "$out" ]] || { echo "Output already exists: $out" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
bash "$repo/hisim/prepare_v5.sh" "$his" "$out/overlay"
model=$(realpath -e "${HBF_MODEL_DIR:?set to local Qwen3-8B}")
worker=$(realpath -e "${V5_WORKER:?set to hbf_v5_replay}")
archive=$(realpath -e "${V5_A100:?set to the GPU capture archive}")
compiler=$(realpath -e "${V5_OUT:?set to compiled frontend bundle}/compiler")
plans=$(realpath -e "${V5_PLANS:?set to rebuilt plans}")
venv=$(realpath -e "${HBF_DOCKER_VENV:?set to local hisim Python environment}")
systemc=$(realpath -e "${HBF_SYSTEMC_ROOT:?set to SystemC installation}")
image=${HBF_DOCKER_IMAGE:-lmsysorg/sglang@sha256:42194170546745092e74cd5f81ad32a7c6e944c7111fe7bf13588152277ff356}
mounts=()
readonly_path() {
    mounts+=(--mount "type=bind,source=$1,target=$1,readonly")
}
for dir in "$repo" "$his" "$model" "$worker" "$archive" "$compiler" "$plans" "$systemc"; do
    readonly_path "$dir"
done
if [[ -n ${HBF_ELFTOOLS_DIR:-} ]]; then
    mounts+=(--mount "type=bind,source=$HBF_ELFTOOLS_DIR,target=/opt/host-pure/elftools,readonly")
fi
allocator=$(ldd "$worker" | awk '/libtcmalloc_minimal.so.4 => \// {print $3}')
if [[ -n "$allocator" ]]; then readonly_path "$allocator"; fi
args=()
while (( $# )); do
    case ${1%%=*} in
        --batch-ir)
            if [[ "$1" == *=* ]]; then value=${1#*=}; else shift; value=$1; fi
            path=$(realpath -e "$value")
            test -f "$path/batch.json"
            readonly_path "$path"
            args+=(--batch-ir "$path")
            ;;
        --placement|--prompt-json|--hardware|--prefix-json|--requests-json|--kernel-streams)
            key=${1%%=*}
            if [[ "$1" == *=* ]]; then value=${1#*=}; else shift; value=$1; fi
            path=$(realpath -e "$value")
            target="$out/${key#--}.json"
            cp "$path" "$target"
            args+=("$key" "$target")
            ;;
        --model|--archive|--output|--plans|--compiler|--worker)
            echo "The launcher manages $1" >&2; exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done
docker run --rm --pull never --network none --shm-size=2g --user "$(id -u):$(id -g)" \
    --workdir "$repo" "${mounts[@]}" \
    --mount "type=bind,source=$out,target=$out" \
    --mount "type=bind,source=$venv,target=/venv,readonly" \
    -e "PYTHONPATH=$out/overlay:$repo:$his:$his/python:/opt/host-pure" \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint /venv/bin/python "$image" -B -m v5ir.run_hisim \
    --model "$model" --output "$out/run" --worker "$worker" --archive "$archive" \
    --compiler "$compiler" --plans "$plans" "${args[@]}"

# 调度器异常退出时，父进程有可能返回零。只接受完整请求的最终回执。
if [[ ! -s "$out/run/request.json" ]]; then
    echo "hisim exited without a completed request: $out/run/request.json" >&2
    exit 1
fi
