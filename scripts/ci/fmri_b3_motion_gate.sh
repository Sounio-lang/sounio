#!/usr/bin/env bash
# L11/B3 gate: rigid 6-DOF motion correction + FD/DVARS.
#   1. the station test passes (analytic ground-truth recovery, FD/DVARS
#      closed forms, identity and integer-shift resampling exactness)
#   2. the committed fixture is byte-identical to the twin generator
#   3. an independent C++23 twin agrees: estimated parameters, corrected
#      volumes and QC series, plus parameter recovery against truth
#   4. the comparison itself can fail: a flipped dump byte must be refused
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
FX=tests/fixtures/fmri
fail() { echo "[b3-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B3 motion gate =="
"$SOUC_BIN" check stdlib/fmri/motion.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b3_motion.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B3_MOTION_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b3-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b3_motion_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
cmp "$TMP_DIR/fx/motion_blobs.f64" "$FX/motion_blobs.f64" || fail "fixture differs from the generator"
echo "[b3-gate] fixture is the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/motion_b3_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" "$FX/motion_blobs.f64" "$TMP_DIR/p.f64" "$TMP_DIR/c.f64" "$TMP_DIR/q.f64" || fail "driver run"
"$TMP_DIR/twin" verify "$FX/motion_blobs.f64" "$TMP_DIR/p.f64" "$TMP_DIR/c.f64" "$TMP_DIR/q.f64" || fail "twin disagree"
echo "[b3-gate] twin agrees (params, corrected, qc) PASS"

# 4. sabotage: flip one byte inside the corrected volumes dump.
cp "$TMP_DIR/c.f64" "$TMP_DIR/sab.f64"
offset=$((8 * 5000 + 3))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/sab.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/sab.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify "$FX/motion_blobs.f64" "$TMP_DIR/p.f64" "$TMP_DIR/sab.f64" "$TMP_DIR/q.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH corrected" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b3-gate] sabotage refused PASS"
echo "FMRI_B3_MOTION_GATE_PASS"
