#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd "$(dirname "$0")" && pwd)
pilot=$(cd "$experiment/../v3-chain-optimization-20261203" && pwd)
ali=/home/ms-admin/workspace/xinhaozhao/ali
native=$pilot/native
gpu=$pilot/gpu_simulator
baseline=$ali/results/qwen3-v3-operator-optimization-20261201/build/native
systemc=$ali/results/qwen3-attention-physical-l2-20261130/deps/systemc-install
sdk=$ali/sim_out_partner_hbf_systemc_0.2.0_linux_x86_64_sc234_20260830

mkdir -p "$experiment/build"
target=hbf_qkv_replay
definitions=()
if [[ ${1:-} == --probe || ${1:-} == --tag-probe ]]; then
    target=hbf_qkv_prefill_probe
    definitions=(-DV3_OPROJ_PREFIX_PROBE)
elif [[ $# -gt 0 ]]; then
    printf 'Usage: %s [--probe|--tag-probe]\n' "$0" >&2
    exit 2
fi
if [[ ${1:-} == --tag-probe ]]; then
    target=hbf_qkv_tag_probe
fi
output=$(mktemp "$experiment/build/$target.XXXXXX")
headers=$(mktemp -d "$experiment/build/headers.XXXXXX")
trap 'rm -f "$output"; rm -r "$headers"' EXIT
cp "$native"/*.hpp "$gpu/longbench"/*.hpp "$headers/"
cp "$experiment/src"/*.hpp "$experiment/src"/*.cpp "$headers/"
if [[ ${1:-} == --tag-probe ]]; then
    cp "$experiment/src/experiments/gpu_l2_tags.hpp" "$headers/"
fi
c++ -std=c++17 -O3 -DNDEBUG -DSC_DISABLE_API_VERSION_CHECK "${definitions[@]}" \
    -I"$headers" -I"$gpu/gemm" -isystem "$systemc/include" \
    "$headers/qkv_replay.cpp" "$headers/memory.cpp" -Wl,-rpath,"$systemc/lib" \
    "$baseline/libhbf_hybrid_systemc.a" "$baseline/libhbf_hybrid.a" \
    "$sdk/lib/libssn_hbf.a" "$systemc/lib/libsystemc.so" -o "$output"
chmod +x "$output"
mv "$output" "$experiment/build/$target"
