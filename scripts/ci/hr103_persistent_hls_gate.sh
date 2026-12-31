#!/usr/bin/env bash
# Compare optimized native code and raw C++ from both Madaros entry points.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
set -u
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
raw=${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}
: "${raw:?set MADAROS_RAW_BIN to a current-source Madaros}"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
python3 -B scripts/ci/hr103_persistent_hls.py "$raw" "$tmp"
"$SOUC_BIN" compile examples/fpga/hr102_accumulator.sio -t fpga-u250 -o "$tmp/wrapper.cpp"
cmp "$tmp/wrapper.cpp" "$tmp/hr9.cpp"
python3 -B scripts/ci/hr101_replay.py "$tmp/trace" "$@"
