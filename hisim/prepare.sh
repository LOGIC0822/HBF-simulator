#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
if (( $# != 1 )); then
    printf 'Usage: %s HISIM_CHECKOUT\n' "$0" >&2
    exit 2
fi
hisim=$(realpath -e "$1")
expected=$(<"$here/base-revision")
actual=$(git -C "$hisim" rev-parse HEAD)
if [[ $actual != "$expected" ]]; then
    printf 'Expected hisim revision %s, found %s.\n' "$expected" "$actual" >&2
    exit 2
fi
if git -C "$hisim" apply --reverse --check "$here/v4.patch" 2>/dev/null; then
    printf 'The v4 patch is already applied to %s.\n' "$hisim"
else
    git -C "$hisim" apply --check "$here/v4.patch"
    git -C "$hisim" apply "$here/v4.patch"
    printf 'Applied the v4 patch to %s.\n' "$hisim"
fi
