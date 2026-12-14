#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd -P)
build_dir=$(realpath -m "${HBF_BUILD_DIR:-"$repo/build"}")
chain=$(realpath -e "${HBF_CHAIN_ROOT:-"$repo/runtime"}")
python=${HBF_PYTHON:-python3}
compiler=${CXX:-c++}
mode=${1:-}
if (( $# > 1 )); then mode=invalid; fi
definitions=()
uses_sdk=true
identity=false
case "$mode" in
    "") target=hbf_qkv_replay; identity=true ;;
    --probe) target=hbf_qkv_prefill_probe; definitions=(-DV3_OPROJ_PREFIX_PROBE); identity=true ;;
    --tag-probe) target=hbf_qkv_tag_probe; definitions=(-DV3_OPROJ_PREFIX_PROBE -DV3_L2_TAG_PROBE); identity=true ;;
    --test-l2) target=test_l2_storage; uses_sdk=false ;;
    --test-contracts) target=test_memory_contracts ;;
    --test-gpu) target=test_gpu_execution ;;
    --test-hbm-topology) target=test_hbm_topology ;;
    --test-hbm-groups) target=test_hbm_channel_groups; uses_sdk=false ;;
    --test-writeback) target=test_hbf_writeback_sdk ;;
    --writeback) target=hbf_kv_save_benchmark ;;
    --v5) target=hbf_v5_replay ;;
    --kv-hbm-pressure) target=hbf_kv_hbm_pressure ;;
    *)
        printf 'Usage: %s [--probe|--tag-probe|--test-l2|--test-contracts|--test-gpu|--test-hbm-topology|--test-hbm-groups|--test-writeback|--writeback|--kv-hbm-pressure|--v5]\n' "$0" >&2
        exit 2
        ;;
esac

mkdir -p "$build_dir"
scratch=$(mktemp -d "$build_dir/compile.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
src=$repo/src
includes=(-I"$src" -I"$src/experiments" -I"$chain/gpu_simulator/longbench" -I"$chain/gpu_simulator/gemm" -I"$chain/native")
libraries=()
if "$uses_sdk"; then
    sdk=$(realpath -e "${HBF_SDK_ROOT:?Set HBF_SDK_ROOT to the SSN HBF SDK installation}")
    systemc=$(realpath -e "${HBF_SYSTEMC_ROOT:-${SYSTEMC_ROOT:?Set HBF_SYSTEMC_ROOT to the SystemC installation}}")
    export HBF_SDK_ROOT="$sdk" HBF_SYSTEMC_ROOT="$systemc"
    includes+=(-isystem "$systemc/include" -isystem "$sdk/include")
    libraries=("$sdk/lib/libssn_hbf.a" "$systemc/lib/libsystemc.so" -Wl,-rpath,"$systemc/lib")
fi

allocator=()
allocator_path=
if [[ ! -v TCMALLOC_LIB ]]; then
    detected=$("$compiler" -print-file-name=libtcmalloc_minimal.so.4)
    if [[ $detected == /* && -r $detected ]]; then TCMALLOC_LIB=$detected; fi
fi
if [[ -n ${TCMALLOC_LIB:-} ]]; then
    allocator_path=$(realpath -e "$TCMALLOC_LIB")
    allocator=(-Wl,-rpath,"$(dirname -- "$allocator_path")" -Wl,--no-as-needed "$allocator_path" -Wl,--as-needed)
fi

case "$mode" in
    --writeback)
        sources=("$src/writeback/main.cpp" "$src/writeback/writeback.cpp")
        ;;
    --v5)
        sources=("$src/v5_replay.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        # Optional GCC profile-guided build. The profile only describes the
        # host program's execution, never simulated hardware or fitted data.
        if [[ -n ${V5_PGO_MODE:-} ]]; then
            profile=$(realpath -e "${V5_PGO_DIR:?Set V5_PGO_DIR to the CPU profile directory}")
            definitions+=("-fprofile-prefix-path=$scratch")
            case "$V5_PGO_MODE" in
                generate) definitions+=("-fprofile-generate=$profile") ;;
                use) definitions+=("-fprofile-use=$profile" -Werror=missing-profile) ;;
                *) echo "Expected V5_PGO_MODE=generate or use" >&2; exit 2 ;;
            esac
        fi
        ;;
    --kv-hbm-pressure)
        sources=("$src/experiments/qwen_kv_hbm_pressure.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    --test-l2|--test-hbm-groups)
        sources=("$repo/tests/$target.cpp" "$src/memory.cpp")
        ;;
    --test-writeback)
        sources=("$repo/tests/test_systemc_writeback.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    --test-*)
        sources=("$repo/tests/$target.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    *)
        sources=("$src/qkv_replay.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
esac

if "$identity"; then
    "$python" -B "$repo/worker_identity.py" snapshot "$chain" "$build_dir/$target" \
        "$scratch/inputs.json" --allocator "$allocator_path"
fi
(
    output="$scratch/$target"
    if [[ "$mode" == --v5 && -n ${V5_PGO_MODE:-} ]]; then
        # GCC names its profile after the output path. Keep the temporary
        # directory out of that name for the second build.
        cd "$scratch"
        output="$target"
    fi
    "$compiler" -std=c++17 -O3 -DNDEBUG -DSC_DISABLE_API_VERSION_CHECK "${definitions[@]}" \
        "${includes[@]}" "${sources[@]}" "${libraries[@]}" "${allocator[@]}" -pthread -o "$output"
)
if "$identity"; then
    "$python" -B "$repo/worker_identity.py" publish "$chain" "$build_dir/$target" \
        "$scratch/$target" "$scratch/inputs.json"
else
    mv "$scratch/$target" "$build_dir/$target"
fi
