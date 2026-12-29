#!/usr/bin/env bash
# L11/B4 gate: nuisance regression (motion expansions, aCompCor, DCT
# basis, least-squares residualization).
#   1. the station test passes (closed-form expansion entries, DCT
#      orthonormality, rank-1 aCompCor recovery, exact residualization,
#      singular refusals including the full-DCT-with-DC design)
#   2. the committed fixture is byte-identical to the twin generator
#   3. an independent C++23 twin agrees: the assembled confound matrix
#      (motion 24 + DCT minus DC + aCompCor 2+2) and the residuals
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
fail() { echo "[b4-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B4 confounds gate =="
"$SOUC_BIN" check stdlib/fmri/confounds.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b4_confounds.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B4_CONFOUNDS_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b4-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b4_confounds_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
cmp "$TMP_DIR/fx/conf_volume.f64" "$FX/confounds_series.f64" || fail "fixture differs from the generator"
echo "[b4-gate] fixture is the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/confounds_b4_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" "$FX/confounds_series.f64" "$TMP_DIR/conf.f64" "$TMP_DIR/resid.f64" || fail "driver run"
"$TMP_DIR/twin" verify "$FX/confounds_series.f64" "$TMP_DIR/conf.f64" "$TMP_DIR/resid.f64" || fail "twin disagree"
echo "[b4-gate] twin agrees (confounds, residuals) PASS"

# 4. sabotage: flip one byte inside the residuals dump.
cp "$TMP_DIR/resid.f64" "$TMP_DIR/sab.f64"
offset=$((8 * 1000 + 3))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/sab.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/sab.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify "$FX/confounds_series.f64" "$TMP_DIR/conf.f64" "$TMP_DIR/sab.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH residuals" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b4-gate] sabotage refused PASS"
echo "FMRI_B4_CONFOUNDS_GATE_PASS"
