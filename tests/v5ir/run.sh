#!/usr/bin/env bash
# Python 3.10 and numpy. All generated outputs stay in the selected run directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
here="$PWD"
archive="$(realpath "$1")"
inputs="$(realpath "$2")"
dest="$(realpath -m "$3")"
if [[ "$dest" != "$archive/"* || -e "$dest" ]]; then
    echo 'Choose a new results subdirectory' >&2
    exit 2
fi
mkdir -p "$dest"
export PYTHONPATH="$here:$here/tests/v5ir"
export PYTHONDONTWRITEBYTECODE=1
export V5_A100="$archive/hbf-v4-phase7-20261208/a100"
export V5_OUT="$inputs"
python3 -m unittest discover -s tests/v5ir -v 2>&1 | tee "$dest/tests.log"
python3 tests/v5ir/validate_frontend.py --archive "$archive" --compiler "$inputs/compiler" \
    --results "$dest/audit" 2>&1 | tee "$dest/run.log"
python3 -m v5ir "$inputs/compiler/mm0.ttir" --binding "$dest/audit/mm0.binding.json" \
    --events "$dest/audit/mm0.events.json"
python3 tests/v5ir/holdout.py "$inputs" "$V5_A100" "$dest/holdout.json"
