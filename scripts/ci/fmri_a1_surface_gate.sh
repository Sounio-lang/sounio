#!/usr/bin/env bash
# L11/A1 gate: GIfTI / .annot readers, typed timing, detrend, z-score, aligned grid.
#   1. the station test passes, refusals included
#   2. an independent C++23 twin agrees: raw SHA-256, labels, aligned values <= 1e-12
#   3. the committed fixtures are the ones the twin generates
#   4. TR in Hz and a band in cycles per TR do not type-check (E041)
#   5. the comparison itself can fail: a one-ulp-scale sabotage must be refused
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
FX=tests/fixtures/fmri/surface
fail() { echo "[a1-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/A1 surface reader gate =="
"$SOUC_BIN" check stdlib/fmri/surface_io.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_a1_surface_io.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q A1_SURFACE_IO_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[a1-gate] station test PASS"

for t in fmri_surface_tr_in_hz fmri_surface_band_cycles_per_tr; do
  if "$SOUC_BIN" check "tests/compile-fail/$t.sio" >"$TMP_DIR/$t.log" 2>&1; then fail "$t was accepted"; fi
  grep -qF 'error[E041]: unit mismatch in call argument' "$TMP_DIR/$t.log" || { cat "$TMP_DIR/$t.log" >&2; fail "$t refused for another reason"; }
  echo "[a1-gate] $t refused (E041) PASS"
done

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/a1_surface_io_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
diff -r "$TMP_DIR/fx" "$FX" || fail "fixtures differ from the generator"

"$SOUC_BIN" compile benchmarks/fmri/ds003720_a1_surface_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" "$FX/ok.func.gii" "$FX/ok.json" 0 "$TMP_DIR/o.f64" >"$TMP_DIR/o.log" || fail "driver run"
"$TMP_DIR/twin" func "$FX/ok.func.gii" "$FX/ok.json" 0 "$TMP_DIR/o.f64" "$TMP_DIR/o.log"
for a in ok dup_colour; do
  "$TMP_DIR/eval" annot "$FX/$a.annot" "$TMP_DIR/l.f64" >"$TMP_DIR/l.log" || fail "annot run"
  "$TMP_DIR/twin" annot "$FX/$a.annot" "$TMP_DIR/l.f64" "$TMP_DIR/l.log"
done

# 5. sabotage: flip one mid-mantissa byte of one aligned value (relative change ~ 1e-7)
cp "$TMP_DIR/o.f64" "$TMP_DIR/s.f64"
# Bash pending port: invert bit six at the witnessed mantissa offset.
offset=$((8 * (4 * 25 + 3) + 3))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/s.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/s.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" func "$FX/ok.func.gii" "$FX/ok.json" 0 "$TMP_DIR/s.f64" "$TMP_DIR/o.log" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH aligned values" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[a1-gate] sabotage refused PASS"
echo "FMRI_A1_SURFACE_GATE_PASS"
