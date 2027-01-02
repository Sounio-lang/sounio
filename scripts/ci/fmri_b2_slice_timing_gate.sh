#!/usr/bin/env bash
# L11/B2 gate: slice timing correction from the BIDS SliceTiming array.
#   1. the station test passes (closed-form shifts, refusals, volume E2E)
#   2. the committed fixtures are byte-identical to the twin generator
#   3. an independent C++23 twin agrees with the Sounio 1-D shift and the
#      volume correction (multiband sidecar, cubic and linear) at 1e-12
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
fail() { echo "[b2-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B2 slice timing gate =="
"$SOUC_BIN" check stdlib/fmri/slice_timing.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
"$SOUC_BIN" run tests/stdlib/fmri/test_b2_slice_timing.sio >"$TMP_DIR/test.log" 2>&1 || { tail -30 "$TMP_DIR/test.log" >&2; fail "station test"; }
grep -q B2_SLICE_TIMING_OK "$TMP_DIR/test.log" || fail "station test marker"
echo "[b2-gate] station test PASS"

g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/stdlib/fmri/twins/b2_slice_timing_twin.cpp -o "$TMP_DIR/twin"
mkdir "$TMP_DIR/fx"; "$TMP_DIR/twin" fixtures "$TMP_DIR/fx"
for f in stc_sidecar_mb2.json stc_sidecar_seq.json stc_series.f64; do
  cmp "$TMP_DIR/fx/$f" "$FX/$f" || fail "fixture $f differs from the generator"
done
echo "[b2-gate] fixtures are the generator output PASS"

"$SOUC_BIN" compile benchmarks/fmri/slice_timing_b2_eval.sio -o "$TMP_DIR/eval" >"$TMP_DIR/compile.log" 2>&1 || { tail -30 "$TMP_DIR/compile.log" >&2; fail "driver compile"; }
chmod +x "$TMP_DIR/eval"
"$TMP_DIR/eval" series "$FX/stc_series.f64" 1 -0.3 1 "$TMP_DIR/s1.f64" || fail "driver series cubic"
"$TMP_DIR/twin" verify-series "$FX/stc_series.f64" 1 -0.3 1 "$TMP_DIR/s1.f64" || fail "twin disagree series cubic"
"$TMP_DIR/eval" series "$FX/stc_series.f64" 2 0.45 0 "$TMP_DIR/s2.f64" || fail "driver series linear"
"$TMP_DIR/twin" verify-series "$FX/stc_series.f64" 2 0.45 0 "$TMP_DIR/s2.f64" || fail "twin disagree series linear"
"$TMP_DIR/eval" volume "$FX/stc_series.f64" "$FX/stc_sidecar_mb2.json" 0.3 1 "$TMP_DIR/v.f64" || fail "driver volume"
"$TMP_DIR/twin" verify-volume "$FX/stc_series.f64" "$FX/stc_sidecar_mb2.json" 0.3 1 "$TMP_DIR/v.f64" || fail "twin disagree volume"
echo "[b2-gate] twin agrees (series + volume) PASS"

# 4. sabotage: flip one byte inside the corrected volume dump.
cp "$TMP_DIR/v.f64" "$TMP_DIR/sab.f64"
offset=$((8 * 100 + 3))
byte=$(od -An -tu1 -j "$offset" -N1 "$TMP_DIR/sab.f64")
printf "%b" "$(printf '\\%03o' "$((byte ^ 64))")" | dd of="$TMP_DIR/sab.f64" bs=1 seek="$offset" conv=notrunc status=none
if "$TMP_DIR/twin" verify-volume "$FX/stc_series.f64" "$FX/stc_sidecar_mb2.json" 0.3 1 "$TMP_DIR/sab.f64" >"$TMP_DIR/sab.log" 2>&1; then fail "sabotaged values accepted"; fi
grep -q "MISMATCH volume" "$TMP_DIR/sab.log" || { cat "$TMP_DIR/sab.log" >&2; fail "sabotage refused for another reason"; }
echo "[b2-gate] sabotage refused PASS"
echo "FMRI_B2_SLICE_TIMING_GATE_PASS"
