#!/usr/bin/env bash
# Default and archive replay require the historical gen2. CI tests a fresh
# compiler with --source-only and can never attest an archive in that mode.
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to the absolute Madaros ELF path}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
export SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
set -u
if [[ ${1:-} == --source-only ]]; then
    [[ $# == 1 ]] || exit 2
    shift
    echo "HR108 current-source host checks only"
else
    bash scripts/ci/gen2_receipt_gate.sh
    receipt=docs/evidence/gen2-fixpoint/9c426c1c12c66b24508ca9a05cf30da1dbcc8a3a53f927db5f301563b41d9aae.receipt
    grep -Fx "gen2_sha256=$(sha256sum "$MADAROS_RAW_BIN" | cut -d' ' -f1)" "$receipt"
fi
sha256sum "$SOUC_BIN"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
for name in counter accumulator; do
    src=examples/fpga/hr102_$name.sio
    for route in compile --native-v2-compile; do
        "$MADAROS_RAW_BIN" "$route" "$src" -t fpga-u250 -o "$work/$name-$route.cpp" |
            grep -F SIO_FPGA_PERSISTENT_V1_OK
    done
    "$SOUC_BIN" compile "$src" -t fpga-u250 -o "$work/$name.cpp"
    cmp "$work/$name.cpp" "$work/$name-compile.cpp"
    cmp "$work/$name.cpp" "$work/$name---native-v2-compile.cpp"
done
"$SOUC_BIN" compile examples/fpga/hr102_counter.sio -o "$work/count"
"$work/count" | grep -Fx HR102_COUNTER_PASS
"$SOUC_BIN" compile examples/fpga/hr108_leave_one_out.sio -o "$work/loo"
"$work/loo" | grep -Fx "HR108_NATIVE_PASS recovered=256"
python3 -B scripts/ci/hr106_hls.py "$work/replay" --prepare "$work/accumulator.cpp"
for test in "$work/replay/hr9_tb.cpp" tests/hardware/hr108_information.cpp; do
    "${CXX:-g++}" -std=c++17 -O2 -fsanitize=undefined -fno-sanitize-recover=all \
        "$test" "$work/accumulator.cpp" -o "$work/test"
    "$work/test"
done
echo HR108_LOCAL_PASS
if (( $# )); then
    test "$#" = 1
    python3 -B scripts/ci/hr108_receipt.py "$1" "$work" > "$work/receipt.json"
    diff -u docs/evidence/hr108.json "$work/receipt.json"
    echo HR108_ARCHIVE_REPLAY_PASS
fi
