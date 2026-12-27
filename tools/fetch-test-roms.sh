#!/bin/sh
# Download the conformance ROMs and CPU vectors that some tests use.
#
# They are not part of this repository. nes-test-roms collects ROMs by many
# authors and has no license of its own; 65x02 is MIT-licensed. Both are pinned
# so results stay comparable.
#
# Usage: tools/fetch-test-roms.sh [directory]   (default: test-roms)
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
dir=${1:-$root/test-roms}
mkdir -p "$dir"

fetch() {
    name=$1 url=$2 commit=$3 paths=$4
    target=$dir/$name
    if [ "$(git -C "$target" rev-parse HEAD 2>/dev/null || true)" = "$commit" ]; then
        printf '%s is already at %s\n' "$name" "$commit"
        return
    fi
    [ -d "$target/.git" ] || git init -q "$target"
    if [ -n "$paths" ]; then
        # Only the listed files; the whole vector set is several gigabytes.
        git -C "$target" config remote.origin.promisor true
        git -C "$target" config remote.origin.partialclonefilter blob:none
        git -C "$target" sparse-checkout set --no-cone "$paths"
    fi
    git -C "$target" config remote.origin.url "$url"
    git -C "$target" fetch -q --depth 1 ${paths:+--filter=blob:none} origin "$commit"
    git -C "$target" checkout -q --detach "$commit"
    printf '%s fetched at %s\n' "$name" "$commit"
}

fetch nes-test-roms https://github.com/christopherpow/nes-test-roms.git \
    95d8f621ae55cee0d09b91519a8989ae0e64753b ''
fetch 65x02 https://github.com/SingleStepTests/65x02.git \
    2f6980a2d95757486c7bee24355c360e40e2a224 '/6502/v1/00.json'
