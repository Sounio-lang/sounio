#!/usr/bin/env bash
# Audit raw reports and traces without touching hardware.
set -eo pipefail
test "$(git rev-parse HEAD)" = 932d54eded455168c9eace41c572b67d9b1c0583
: "${MADAROS_RAW_BIN:?HR12 gen2}"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN"
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
set -u
lab=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
python3 -B "$here/f32.py" "$lab"
python3 -B scripts/ci/hr106_hls.py "$lab/hr10.6" | cmp - "$lab/hr10.6/audit.json"
python3 -B scripts/ci/hr107_physical.py "$lab/hr10.7" >"$tmp/hr107.json"
echo HR_C1_HR106_HR107_PASS
python3 -B tools/ir/packed_hls.py tests/fixtures/hr117/packed.sio pipeline 16387 "$tmp/calibration"
python3 -B scripts/ci/hr118_audit.py "$tmp/calibration" "$lab/hr11.8/raw" | cmp - docs/evidence/hr118.json
bash scripts/ci/hr119_holdout.sh "$tmp/holdout" "$lab/hr11.9/raw" | cmp - docs/evidence/hr119.json
echo HR_C1_HR118_HR119_PASS
src=examples/fpga/hr120_recover.sio
"$SOUC_BIN" compile "$src" -t fpga-u250 -o "$tmp/kernel.cpp"
cmp "$tmp/kernel.cpp" "$lab/hr12.0/gen2.cpp"
raw="$lab/hr12.0/raw"
python3 -B scripts/ci/hr120_audit.py "$raw" "$tmp/kernel.cpp" --route \
    --board "$raw/board.bin" --log "$raw/u250-44815.log" | cmp - docs/evidence/hr120.json
build() {
    g++ -O2 -std=c++17 -fsanitize=undefined,bounds -fno-sanitize-recover=all "$1" "$2" -o "$tmp/test"
    "$tmp/test"
}
build "$tmp/kernel.cpp" "$here/frame.cpp"
# A synthetic fault at x=0, outside the historical testbench's three side values.
sed '/out\[i\] = ((k /a\        if (side == 0) out[i] ^= 1;' "$tmp/kernel.cpp" >"$tmp/mutant.cpp"
diff <(grep 'const unsigned long long [abck] =' "$tmp/kernel.cpp") <(grep 'const unsigned long long [abck] =' "$tmp/mutant.cpp")
build "$tmp/mutant.cpp" scripts/ci/hr120/tb.cpp
if build "$tmp/mutant.cpp" "$here/frame.cpp" >"$tmp/fault" 2>&1; then exit 1; fi
grep -Fx 'valid round trip' "$tmp/fault"
echo HR_C1_NEW_WITNESS_REJECTS_MUTANT
