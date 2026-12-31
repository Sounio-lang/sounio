#!/usr/bin/env bash
# L11/B9 gate: PE-constrained spline SDC field, unwarp, and
# boundary-objective field estimation.
#   1. module checks (sdc.sio standalone)
#   2. slice-1 test: partition of unity, identity, exact
#      integer shift, interior linear reproduction, Jacobian
#      modulation factor, bound + foldover refusals
#   3. slice-2 test: synthetic field recovery against the
#      boundary objective (cost rise + field RMS criteria)
#      and the bending-energy closed form
# A C++23 numeric twin for the spline core is a recorded
# follow-up; the closed forms above are exact identities,
# not tolerances fitted to the implementation.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
fail() { echo "[b9-gate] FAIL: $*" >&2; exit 1; }

echo "== L11/B9 sdc gate =="
"$SOUC_BIN" check stdlib/fmri/sdc.sio >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; fail "module check"; }
echo "[b9-gate] module check PASS"
"$SOUC_BIN" run tests/stdlib/fmri/test_b9_sdc.sio >"$TMP_DIR/test1.log" 2>&1 || { tail -30 "$TMP_DIR/test1.log" >&2; fail "slice-1 test"; }
grep -q B9_SDC_OK "$TMP_DIR/test1.log" || fail "slice-1 marker"
echo "[b9-gate] slice-1 field/unwarp test PASS"
"$SOUC_BIN" run tests/stdlib/fmri/test_b9_sdc_estimate.sio >"$TMP_DIR/test2.log" 2>&1 || { tail -30 "$TMP_DIR/test2.log" >&2; fail "slice-2 test"; }
grep -q B9_EST_OK "$TMP_DIR/test2.log" || fail "slice-2 marker"
echo "[b9-gate] slice-2 estimation test PASS"
echo "FMRI_B9_SDC_GATE_PASS"
