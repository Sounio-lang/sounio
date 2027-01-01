#!/usr/bin/env bash
# Run in an allocated CUDA worker with MADAROS_RAW_BIN set to the candidate.
set -euo pipefail
cd "$(dirname "$0")/../../.."
o=${1:?usage: device-gate.sh NEW_OUTPUT_DIRECTORY}
mkdir "$o"
o=$(cd "$o" && pwd)
source scripts/lib/resolve_souc.sh
export SOUNIO_SOUC_ENGINE=madaros SOUNIO_STDLIB_PATH=$PWD/stdlib
c=tests/gpu/carry_word
if [[ -n "${SOUNIO_CARRY_DRIVER:-}" ]]; then
    cp "$SOUNIO_CARRY_DRIVER" "$o/driver"
else
    "${CXX:-c++}" -std=c++23 -O2 -Wall -Wextra -Werror "$c/driver.cpp" -ldl -o "$o/driver"
fi
run_case() {
    local t=$1 f=$2 mode=$3 expected=$4 rc=0
    "$SOUC_BIN" check "$f" >"$o/$t.check" 2>&1
    "$SOUC_BIN" build "$f" --backend gpu --gpu-target "${5:-cuda-sm80}" -o "$o/$t.ptx" >"$o/$t.build" 2>&1 || rc=$?
    if [[ $mode == refuse ]]; then
        [[ $rc == 1 && ! -e $o/$t.ptx ]]
        grep -Fq "$expected" "$o/$t.build"
    else
        [[ $rc == 0 && -s $o/$t.ptx ]]
        "$o/driver" "$o/$t.ptx" "$mode" >"$o/$t.device" 2>&1 || rc=$?
        cat "$o/$t.device"
        [[ $rc == "$expected" ]]
    fi
    echo "PASS $t"
}
for m in i32 i64 u32 u64; do run_case "bits_$m" "$c/bits_$m.sio" "$m" 0; done
f=$c/carry_word.sio
run_case carry "$f" carry 0
run_case remainder "$c/remainder.sio" carry 0
for m in dynamic overshift; do run_case "$m" "$c/refuse_$m.sio" refuse 'constant count'; done
for m in metal all; do run_case "$m" "$f" refuse 'only by the PTX backend' "$m"; done
sed 's/65535/65534/' "$f" >"$o/mask.sio"
sed 's/>> 16/>> 15/' "$f" >"$o/shift.sio"
sed 's/av + bv + cv/av + bv/' "$f" >"$o/carryin.sio"
for m in mask shift carryin; do run_case "$m" "$o/$m.sio" carry 2; done
