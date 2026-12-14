#!/bin/bash
# Make a private overlay without modifying the installed hisim checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
base=$(realpath -e "${1:?pass a hisim checkout prepared for v4}")
output=$(realpath -m "${2:?pass a new overlay directory}")
src="$base/tools/sglang-simulator/src"
test -f "$src/sglang_simulator/time_predictor/hisim_v4.py" || { echo "Apply hisim/prepare.sh to a clean checkout first." >&2; exit 2; }
mkdir "$output"
cp -r "$src/sglang_simulator" "$output/"
cd "$output"
patch --batch --forward -p1 < "$here/v5.patch"

