#!/bin/sh
# Build Eight Is a Crowd. Needs Python 3 and cc65 (ca65 and ld65).
# Usage: game/build.sh [output directory]      default: game/build
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/build}
mkdir -p "$out"
"${PYTHON:-python3}" "$here/assets.py" "$out"
"${CA65:-ca65}" -g -I "$out" --bin-include-dir "$out" -o "$out/crowd.o" "$here/crowd.s"
"${LD65:-ld65}" -C "$here/nrom.cfg" -Ln "$out/eight-is-a-crowd.lbl" -o "$out/eight-is-a-crowd.nes" "$out/crowd.o"
echo "Built $out/eight-is-a-crowd.nes"
