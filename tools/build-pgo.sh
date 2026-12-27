#!/bin/sh
# Build a release binary with profile-guided optimization.
#
# The emulator's hot loop is a large branch-dense state machine, so the
# compiler's static branch and layout guesses cost real throughput. This script
# runs the ordinary two-stage LLVM PGO flow against a workload you supply:
# build an instrumented binary, replay a movie through it, merge the raw
# counters, and rebuild with the profile.
#
# PGO changes only code layout, inlining, and branch weights. It cannot change
# emulated results, and the caller should still verify the replay control hash
# from the optimized binary.
#
# Usage: tools/build-pgo.sh <rom> <movie> [package] [profile-frames] [features]
#   rom             your own Super Mario Bros. (World) dump
#   movie           a full-game movie for it (.fm2, .bk2, or .nesreplay)
#   package         cargo package to build (default: search-harness)
#   profile-frames  frames of the profile workload (default: 3000)
#   features        cargo features to enable (default: none)
#
# A profile only describes the build it was taken from, so the feature set is
# applied to both stages and the workload runs on the engine those features
# select: enabling the JIT profiles the JIT's own hot path, which is a
# different set of branches from the interpreter's.
#
# The optimized binary is left in target/pgo/release/<binary>.
set -eu

if [ $# -lt 2 ]; then
    printf 'Usage: %s <rom> <movie> [package] [profile-frames] [features]\n' "$0" >&2
    exit 2
fi
rom=$(realpath -- "$1")
baseline=$(realpath -- "$2")
package=${3:-search-harness}
frames=${4:-3000}
features=${5:-}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"

profdata_tool=$(xcrun --find llvm-profdata 2>/dev/null || command -v llvm-profdata || true)
if [ -z "$profdata_tool" ]; then
    printf 'llvm-profdata is unavailable; install the LLVM tools to build with PGO.\n' >&2
    exit 2
fi

raw_dir="$root/target/pgo-profile"
merged="$raw_dir/merged.profdata"
rm -rf "$raw_dir"
mkdir -p "$raw_dir"

if [ -n "$features" ]; then
    set -- --features "$features"
else
    set --
fi

case "$features" in
    *jit*) engine=jit ;;
    *) engine=interpreter ;;
esac

printf 'Stage 1/3: building instrumented %s\n' "$package"
RUSTFLAGS="-Cprofile-generate=$raw_dir" cargo build --release -p "$package" "$@" \
    --target-dir target/pgo-instrumented >/dev/null

printf 'Stage 2/3: profiling %s frames on the %s engine\n' "$frames" "$engine"
case "$package" in
    nes-runner)
        # The headless benchmark is the shape the search workers run.
        "target/pgo-instrumented/release/nes-runner" benchmark "$rom" "$frames" 2 1 \
            --engine "$engine" --headless-video >/dev/null
        ;;
    *)
        # Cover both execution shapes the harness uses: an unobserved replay,
        # whose PPU dots run in long deferred batches, and an observed
        # measurement, which brings the PPU current at every instruction. A
        # profile from only one of them slows the other down.
        "target/pgo-instrumented/release/$package" replay "$rom" "$baseline" \
            --engine "$engine" >/dev/null
        "target/pgo-instrumented/release/$package" measure-smb1 "$rom" "$baseline" \
            --level 3:0 --engine "$engine" >/dev/null
        ;;
esac

"$profdata_tool" merge -o "$merged" "$raw_dir"

printf 'Stage 3/3: rebuilding %s with the profile\n' "$package"
RUSTFLAGS="-Cprofile-use=$merged" cargo build --release -p "$package" "$@" \
    --target-dir target/pgo >/dev/null

printf 'Optimized binary: target/pgo/release/%s\n' "$package"
