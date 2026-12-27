#!/usr/bin/env bash
# Exercise the caller-owned Sounio state with the selected native compiler.
set -eo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
set -u
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
for src in stdlib/hardware/reversible_f32.sio examples/fpga/hr101_explicit_state.sio tests/hardware/hr101_trace.sio; do
    "$SOUC_BIN" check "$src"
done
"$SOUC_BIN" compile examples/fpga/hr101_explicit_state.sio -o "$tmp/demo"
"$tmp/demo" | grep -Fx HR101_EXPLICIT_STATE_PASS
"$SOUC_BIN" compile tests/hardware/hr101_trace.sio -o "$tmp/trace"
python3 -B scripts/ci/hr101_replay.py "$tmp/trace" "$@"
