#!/usr/bin/env bash
# L11/B8 gate (slice 1): volumetric rigid coregistration scores +
# pattern-search estimator.
#   1. the station test passes (analytic recovery, exact identities,
#      shape and budget refusals)
#   2. the committed fixtures are byte-identical to the twin generator
#   3. an independent C++23 twin agrees: estimated params (within one
#      finest pattern step), recomputed scores, recovery vs truth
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
fail() { echo "[b8-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B8 coreg gate =="
"$SOUC_BIN" check stdlib/fmri/coreg_vol.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b8_coreg_vol.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B8_COREG_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b8-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b8_coreg_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
cmp "$TMP_DIR/fx/coreg_fixed.f64" "$FX/coreg_fixed.f64" || fail "fixed fixture differs from the generator"
cmp "$TMP_DIR/fx/coreg_moving.f64" "$FX/coreg_moving.f64" || fail "moving fixture differs from the generator"
echo "[b8-gate] fixtures are the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/coreg_b8_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" "$FX/coreg_fixed.f64" "$FX/coreg_moving.f64" "$TMP_DIR/p.f64" "$TMP_DIR/s.f64" >"$TMP_DIR/eval.log" 2>&1 || { cat "$TMP_DIR/eval.log" >&2; fail "driver run"; }
grep -q COREG_EVAL_OK "$TMP_DIR/eval.log" || fail "driver marker"
"$TMP_DIR/twin" verify "$FX/coreg_fixed.f64" "$FX/coreg_moving.f64" "$TMP_DIR/p.f64" "$TMP_DIR/s.f64" || fail "twin disagree"
echo "[b8-gate] twin agrees (params, scores, recovery) PASS"

# 4. sabotage: flip one byte inside the params dump.
cp "$TMP_DIR/p.f64" "$TMP_DIR/sab.f64"
offset=$((8 * 0 + 6))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/sab.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/sab.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify "$FX/coreg_fixed.f64" "$FX/coreg_moving.f64" "$TMP_DIR/sab.f64" "$TMP_DIR/s.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH params" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b8-gate] sabotage refused PASS"
echo "FMRI_B8_COREG_GATE_PASS"
