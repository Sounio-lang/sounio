#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${MADAROS_RAW_BIN:?set MADAROS_RAW_BIN to a current Madaros ELF}"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
export SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
source scripts/lib/gate_assert.sh
gate_name hr111_ir
set -u
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
sha256sum "$MADAROS_RAW_BIN"
"$SOUC_BIN" compile tools/ir/information.sio -o "$work/info"
cp tests/fixtures/hr111/words.sio "$work/"
cp examples/fpga/hr102_accumulator.sio "$work/accumulator.sio"
sed -e 's/use hardware::reversible_f32::{f32_step, F32_QUERY}/const F32_QUERY: i64 = 8589934592/' \
    -e 's/f32_step(/hr9(/g' tests/hardware/hr101_trace.sio >> "$work/accumulator.sio"
for name in words accumulator; do
    (cd "$work"; SOUNIO_NV2_IR_TRACE=1 "$MADAROS_RAW_BIN" build "$name.sio" -o "$name.elf" >"$name.log" 2>&1) ||
        { cat "$work/$name.log"; exit 1; }
    grep '^NV2_IR ' "$work/$name.log" > "$work/$name.tr"
done
chmod u+x "$work"/{words.elf,accumulator.elf,info}
"$work/words.elf"
python3 -B scripts/ci/hr101_replay.py "$work/accumulator.elf"
PYTHONPATH="$PWD/tools/ir" python3 -B scripts/ci/hr111_ir_test.py "$work"
# HR-C.3 measured 238 obligations on this fixed-seed corpus. A truncated
# certificate file can still elaborate, so check its coverage first.
obligations=$(count_matches '^example ' "$work/Certificates.lean")
require_min_count "$obligations" 238 "HR11.1 Lean obligations"
cd formal
lean -o "$work/SCWordInformation.olean" SCWordInformation.lean
LEAN_PATH="$work" lean "$work/Certificates.lean"
echo "HR111_LEAN_PASS obligations=$obligations"
# A nonzero difference of 1 does not collide under doubling.
sed 's/affine_loss 2 9223372036854775808 /affine_loss 2 1 /' "$work/Certificates.lean" > "$work/Invalid.lean"
if LEAN_PATH="$work" lean "$work/Invalid.lean" > "$work/invalid.log" 2>&1; then
    echo "accepted an invalid collision" >&2
    exit 1
fi
grep -q 'decide' "$work/invalid.log"
echo HR111_FALSE_COLLISION_REJECTED
