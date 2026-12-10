#!/usr/bin/env bash
# ADR-036 Station S4 verification gate.
# Verifies:
#   - stdlib/fmri/hrf_weighted_fc.sio checks cleanly
#   - spm_hrf [6, 16, 1, 1, 6, 0, 32] (peak in [4.5, 5.5] s at dt=0.1 s, sum == 1.0)
#   - compute_boxcar_hrf_weights_into (microtime = 16, rectified)
#   - conn_weighted_fc (r_w, beta_w, z_w, Bartlett & xDF n_eff)
#   - 1,000-replicate AR(1) rho=0.5, n=180 calibration (empirical SD within 5% of
#     1/sqrt(n_eff - 3), naive 1/sqrt(n - 3) underestimates by ~1.29x)
#   - C++23 twin parity (|delta| < 1e-12 across HRF, weights, FC, Bartlett & xDF)
#   - benchmarks/fmri/ds000102_s4_n29_salience_eval.sio checks cleanly
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "== ADR-036 S4 Gate =="

for sym in "pub fn spm_hrf_into" "pub fn compute_boxcar_hrf_weights_into" "pub fn conn_weighted_fc" "pub fn bartlett_neff" "pub fn xdf_neff"; do
  if ! grep -q "$sym" "$ROOT_DIR/stdlib/fmri/hrf_weighted_fc.sio"; then
    echo "[s4-gate] FAIL: $sym missing from stdlib/fmri/hrf_weighted_fc.sio" >&2
    exit 1
  fi
done

for mod in \
  stdlib/fmri/hrf_weighted_fc.sio \
  tests/stdlib/fmri/test_s4_hrf_xdf_e2e.sio \
  benchmarks/fmri/ds000102_s4_n29_salience_eval.sio
do
  echo "[s4-gate] >>> check $mod"
  "$SOUC_BIN" check "$mod" >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; exit 1; }
done

echo "[s4-gate] >>> run test_s4_hrf_xdf_e2e.sio"
"$SOUC_BIN" run "tests/stdlib/fmri/test_s4_hrf_xdf_e2e.sio" >"$TMP_DIR/s4.out" 2>&1 || { cat "$TMP_DIR/s4.out" >&2; exit 1; }
if ! grep -q "S4_HRF_XDF_E2E_OK" "$TMP_DIR/s4.out"; then
  cat "$TMP_DIR/s4.out" >&2
  echo "[s4-gate] FAIL: missing S4_HRF_XDF_E2E_OK" >&2
  exit 1
fi
grep -E "S4_HRF_01|S4_CONN_|S4_DIRECT|S4_CAL_|S4_HRF_XDF_E2E_OK" "$TMP_DIR/s4.out"

twin_bin=""
if command -v g++ >/dev/null 2>&1; then
  twin_bin="$TMP_DIR/s4_hrf_xdf_twin"
  g++ -std=c++23 -O2 -Wall -Wextra -Werror "$ROOT_DIR/tests/stdlib/fmri/twins/s4_hrf_xdf_twin.cpp" -o "$twin_bin"
elif [[ -n "${SMYRNIS_TWINS_DIR:-}" && -x "${SMYRNIS_TWINS_DIR}/s4_hrf_xdf_twin" ]]; then
  twin_bin="${SMYRNIS_TWINS_DIR}/s4_hrf_xdf_twin"
else
  echo "[s4-gate] WARN: neither g++ nor SMYRNIS_TWINS_DIR/s4_hrf_xdf_twin present; skipping twin" >&2
  twin_bin=""
fi

if [[ -n "$twin_bin" ]]; then
  echo "[s4-gate] >>> twin s4_hrf_xdf_twin"
  "$twin_bin" "$TMP_DIR/s4.out" >"$TMP_DIR/twin.out" 2>&1 || { cat "$TMP_DIR/twin.out" >&2; exit 1; }
  if ! grep -q "S4_CPP23_TWIN_PARITY_PASS" "$TMP_DIR/twin.out"; then
    cat "$TMP_DIR/twin.out" >&2
    echo "[s4-gate] FAIL: s4_hrf_xdf_twin missing S4_CPP23_TWIN_PARITY_PASS" >&2
    exit 1
  fi
  cat "$TMP_DIR/twin.out"
  echo "[s4-gate] <<< twin s4_hrf_xdf_twin PASS"
fi

echo "FMRI_SMYRNIS_S4_GATE_PASS"
