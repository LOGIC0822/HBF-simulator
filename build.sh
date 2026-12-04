#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd "$(dirname "$0")" && pwd)
ali=/home/ms-admin/workspace/xinhaozhao/ali
systemc=${SYSTEMC_ROOT:-$ali/results/qwen3-attention-physical-l2-20261130/deps/systemc-install}
sdk=${HBF_SDK_ROOT:-$ali/sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830}

mode=${1:-}
if [[ $# -gt 1 ]]; then mode=invalid; fi
definitions=()
case "$mode" in
    "") target=hbf_qkv_replay ;;
    --probe) target=hbf_qkv_prefill_probe; definitions=(-DV3_OPROJ_PREFIX_PROBE) ;;
    --tag-probe) target=hbf_qkv_tag_probe; definitions=(-DV3_OPROJ_PREFIX_PROBE) ;;
    --writeback) target=hbf_kv_save_benchmark ;;
    --test-writeback) target=test_hbf_writeback_sdk ;;
    *)
        printf 'Usage: %s [--probe|--tag-probe|--writeback|--test-writeback]\n' "$0" >&2
        exit 2
        ;;
esac

mkdir -p "$experiment/build"
scratch=$(mktemp -d "$experiment/build/compile.XXXXXX")
trap 'rm -r "$scratch"' EXIT
src=$experiment/src
includes=(-I"$src")
case "$mode" in
    --writeback)
        sources=("$src/writeback/main.cpp" "$src/writeback/writeback.cpp")
        ;;
    --test-writeback)
        sources=("$experiment/tests/test_systemc_writeback.cpp" "$src/memory.cpp" "$src/systemc_device.cpp")
        ;;
    *)
        root=$experiment/..
        if [[ ! -d "$root/v3-chain-optimization-20261203" ]]; then
            root=/home/ms-admin/workspace1/yiming
        fi
        pilot=$(cd "${V3_DEPENDENCY_ROOT:-$root}/v3-chain-optimization-20261203" && pwd)
        headers=$scratch/headers
        mkdir "$headers"
        cp "$pilot/native"/*.hpp "$pilot/gpu_simulator/longbench"/*.hpp "$headers/"
        cp "$src"/*.hpp "$src"/*.cpp "$headers/"
        if [[ $mode == --tag-probe ]]; then
            cp "$src/experiments/gpu_l2_tags.hpp" "$headers/"
        fi
        includes=(-I"$headers" -I"$pilot/gpu_simulator/gemm")
        sources=("$headers/qkv_replay.cpp" "$headers/memory.cpp" "$headers/systemc_device.cpp")
        ;;
esac
c++ -std=c++17 -O3 -DNDEBUG -DSC_DISABLE_API_VERSION_CHECK "${definitions[@]}" \
    "${includes[@]}" -isystem "$systemc/include" -isystem "$sdk/include" \
    "${sources[@]}" -Wl,-rpath,"$systemc/lib" \
    "$sdk/lib/libssn_hbf.a" "$systemc/lib/libsystemc.so" -pthread -o "$scratch/$target"
chmod +x "$scratch/$target"
mv "$scratch/$target" "$experiment/build/$target"
