#!/usr/bin/env bash
# Run every ROM of the nes-test-roms manifest, several at a time.
#
# Usage: tools/run-conformance.sh [jobs] [run-suite options...]
#
# PASS and FAIL come from the ROM's own verdict. SAME and DIFF are for ROMs
# that only draw a picture: they say whether the picture is identical to the one
# the collection's author recorded, with a different emulator. A DIFF is a
# difference to look at, not a known error, so only FAIL makes this script fail.
#
# Results are written to target/conformance.txt.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
jobs=${1:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
shift || true
roms=${NES_TEST_ROMS:-test-roms/nes-test-roms}
manifest=$roms/test_roms.xml
[ -f "$manifest" ] || { echo "$manifest is missing: run tools/fetch-test-roms.sh" >&2; exit 2; }

cargo build --release -p nes-runner
runner=${CARGO_TARGET_DIR:-target}/release/nes-runner
mkdir -p target
out=target/conformance.txt

# The two longest recordings go first so that they do not finish last.
names() { sed -n 's/.*filename="\([^"]*\)".*/\1/p' "$manifest" | sort -u; }
{ names | grep -E 'PCM\.demo|thorough_test'; names | grep -vE 'PCM\.demo|thorough_test'; } |
    tr '\n' '\0' |
    xargs -0 -n 1 -P "$jobs" sh -c '"$0" run-suite "$@" || true' "$runner" "$manifest" "${@}" --only |
    grep -E '^(PASS|FAIL|SAME|DIFF) ' | sort -u > "$out"

grep -E '^(FAIL|DIFF) ' "$out" || true
count() { grep -c "^$1 " "$out" || true; }
listed=$(grep -c 'filename="' "$manifest")
printf 'listed=%s pass=%s fail=%s picture_same=%s picture_diff=%s\n' \
    "$listed" "$(count PASS)" "$(count FAIL)" "$(count SAME)" "$(count DIFF)"
[ "$(count FAIL)" = 0 ]
