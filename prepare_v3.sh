#!/usr/bin/env bash
set -euo pipefail

source_root=$(cd "$(dirname "$0")" && pwd -P)
if (( $# != 2 )); then
    printf 'Usage: %s ARCHIVED_CHAIN RUNTIME_CHAIN\n' "$0" >&2
    exit 2
fi
baseline=$(realpath -e "$1")
target=$(realpath -m "$2")
if [[ -e "$target" || -L "$target" ]]; then
    printf 'Runtime chain already exists: %s\n' "$target" >&2
    exit 1
fi
mkdir -p "$(dirname "$target")"
stage=$(mktemp -d "$(dirname "$target")/.v3-chain.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp -a "$baseline"/{gpu_simulator,native,run.py,evaluate.py,measurements.py} "$stage/"
mkdir "$stage/runs"
ln -s "$(realpath -e "$baseline/runs/wave-weights")" "$stage/runs/wave-weights"
patch --batch --forward -p1 -d "$stage" < "$source_root/v3-runtime.patch"
mv -T "$stage" "$target"
printf 'Prepared v3 runtime at %s\n' "$target"
