#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
set -u
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
# Exercise both Madaros entry points directly, bypassing wrapper command rewriting.
raw=${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}
: "${raw:?set MADAROS_RAW_BIN to a current-source Madaros}"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
"$SOUC_BIN" check examples/fpga/hr102_counter.sio
"$SOUC_BIN" check examples/fpga/hr102_accumulator.sio
python3 -B scripts/ci/hr102_persistent.py "$raw" "$tmp"
python3 -B scripts/ci/hr101_replay.py "$tmp/trace" "$@"
