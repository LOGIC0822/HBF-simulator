#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd "$(dirname "$0")" && pwd)
ali=${HBF_WORKSPACE_ROOT:-/home/ms-admin/workspace/xinhaozhao/ali}
results=${HBF_RESULTS_ROOT:-"$ali/results"}
systemc=${HBF_SYSTEMC_ROOT:-${SYSTEMC_ROOT:-"$results/qwen3-attention-physical-l2-20261130/deps/systemc-install"}}
systemc=$(realpath -m -- "$systemc")
build_dir=${HBF_BUILD_DIR:-"$experiment/build"}
sdk=${HBF_SDK_ROOT:-$ali/sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830}

allocator=()
allocator_path=
if [[ ! -v TCMALLOC_LIB ]]; then
    detected_allocator=$(c++ -print-file-name=libtcmalloc_minimal.so.4)
    if [[ $detected_allocator == /* && -f $detected_allocator && -r $detected_allocator ]]; then
        TCMALLOC_LIB=$detected_allocator
    fi
fi
if [[ -n ${TCMALLOC_LIB:-} ]]; then
    if ! allocator_path=$(realpath -e -- "$TCMALLOC_LIB") || [[ ! -f $allocator_path || ! -r $allocator_path ]]; then
        printf 'TCMALLOC_LIB is not a readable shared library: %s\n' "$TCMALLOC_LIB" >&2
        exit 2
    fi
    allocator=(-Wl,-rpath,"$(dirname -- "$allocator_path")" -Wl,--no-as-needed "$allocator_path" -Wl,--as-needed)
fi

mode=${1:-}
if [[ $# -gt 1 ]]; then mode=invalid; fi
definitions=()
case "$mode" in
    "") target=hbf_qkv_replay ;;
    --probe) target=hbf_qkv_prefill_probe; definitions=(-DV3_OPROJ_PREFIX_PROBE) ;;
    --tag-probe) target=hbf_qkv_tag_probe; definitions=(-DV3_OPROJ_PREFIX_PROBE -DV3_L2_TAG_PROBE) ;;
    --test-l2) target=test_l2_storage ;;
    --writeback) target=hbf_kv_save_benchmark ;;
    --test-writeback) target=test_hbf_writeback_sdk ;;
    --test-read-coalescing) target=test_read_coalescing ;;
    --test-hbm-topology) target=test_hbm_topology ;;
    --test-hbm-groups) target=test_hbm_channel_groups ;;
    --scenario) target=hbf_scenario_replay ;;
    --read-probe) target=hbf_read_probe ;;
    *)
        printf 'Usage: %s [--probe|--tag-probe|--test-l2|--writeback|--test-writeback|--test-read-coalescing|--test-hbm-topology|--test-hbm-groups|--scenario|--read-probe]\n' "$0" >&2
        exit 2
        ;;
esac

mkdir -p "$build_dir"
scratch=$(mktemp -d "$build_dir/compile.XXXXXX")
trap 'rm -r "$scratch"' EXIT
src=$experiment/src
includes=(-I"$src")
device_libs=("$sdk/lib/libssn_hbf.a" "$systemc/lib/libsystemc.so")
case "$mode" in
    --writeback)
        sources=("$src/writeback/main.cpp" "$src/writeback/writeback.cpp")
        ;;
    --test-writeback)
        sources=("$experiment/tests/test_systemc_writeback.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    --test-read-coalescing)
        sources=("$experiment/tests/test_read_coalescing.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    --test-hbm-topology)
        sources=("$experiment/tests/test_hbm_topology.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    --test-hbm-groups)
        sources=("$experiment/tests/test_hbm_channel_groups.cpp" "$src/memory.cpp")
        device_libs=()
        ;;
    --scenario)
        sources=("$experiment/scenarios/device_replay.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    --read-probe)
        sources=("$experiment/scenarios/read_probe.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    *)
        root=$experiment/..
        if [[ ! -d "$root/v3-chain-optimization-20261203" ]]; then
            root=/home/ms-admin/workspace1/yiming
        fi
        pilot=$(realpath -e -- "${HBF_CHAIN_ROOT:-"${V3_DEPENDENCY_ROOT:-$root}/v3-chain-optimization-20261203"}")
        if [[ $mode != --test-l2 ]]; then
            python=${HBF_PYTHON:-python3}
            "$python" -B "$experiment/worker_identity.py" snapshot "$pilot" "$build_dir/$target" \
                "$scratch/inputs.json" --allocator "$allocator_path"
        fi
        headers=$scratch/headers
        mkdir "$headers"
        cp "$pilot/native"/*.hpp "$pilot/gpu_simulator/longbench"/*.hpp "$headers/"
        cp "$src"/*.hpp "$src"/*.cpp "$headers/"
        cp "$src/experiments/gpu_l2_tags.hpp" "$headers/"
        includes=(-I"$headers" -I"$pilot/gpu_simulator/gemm")
        if [[ $mode == --test-l2 ]]; then
            sources=("$experiment/tests/test_l2_storage.cpp" "$headers/memory.cpp")
            device_libs=()
        else
            sources=("$headers/qkv_replay.cpp" "$headers/memory.cpp" "$headers/systemc_device.cpp")
        fi
        ;;
esac
c++ -std=c++17 -O3 -DNDEBUG -DSC_DISABLE_API_VERSION_CHECK "${definitions[@]}" \
    "${includes[@]}" -isystem "$systemc/include" -isystem "$sdk/include" \
    "${sources[@]}" -Wl,-rpath,"$systemc/lib" \
    "${device_libs[@]}" "${allocator[@]}" -pthread -o "$scratch/$target"
chmod +x "$scratch/$target"
case $target in
    hbf_qkv_*)
        "$python" -B "$experiment/worker_identity.py" publish "$pilot" "$build_dir/$target" \
            "$scratch/$target" "$scratch/inputs.json"
        ;;
    *) mv "$scratch/$target" "$build_dir/$target" ;;
esac
