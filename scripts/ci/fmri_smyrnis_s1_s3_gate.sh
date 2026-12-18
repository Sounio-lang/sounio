#!/usr/bin/env bash
# ADR-036 Stations S1 + S3 verification gate.
# Verifies:
#   S1: Exact math::pure integration in stdlib/fmri/{connectivity,pipeline_real,pipeline}.sio,
#       two-pass centered Pearson correlation, SPM12 DCT-II high-pass filter (K=6 at N=180,TR=2,T0=128),
#       and C++23 twin parity (|delta| < 1e-12).
#   S3: stdlib/fmri/rt_exgaussian.sio (trial cleaning, RTSD/RTCV, stable erfcx log-density,
#       egfit moment start + BFGS MLE, observed 3x3 Hessian -> CovarianceMatrix, B=200 bootstrap
#       + lowered confidence for n < 100 or ill-conditioned Hessian, closed-form LN & IG MLEs,
#       AIC & Akaike weights, split-half Spearman-Brown & ICC(2,1)), Monte Carlo calibration,
#       and C++23 twin parity (|delta| < 1e-5 relative).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "== ADR-036 S1 + S3 Gate =="

# Structural checks for S1
if ! grep -q "pub fn dct_highpass_k" "$ROOT_DIR/stdlib/fmri/connectivity.sio"; then
  echo "[s1-s3-gate] FAIL: dct_highpass_k missing from stdlib/fmri/connectivity.sio" >&2
  exit 1
fi
if grep -q "2.718281828" "$ROOT_DIR/stdlib/fmri/connectivity.sio"; then
  echo "[s1-s3-gate] FAIL: legacy approximate log loop still present in stdlib/fmri/connectivity.sio" >&2
  exit 1
fi

for mod in \
  stdlib/fmri/connectivity.sio \
  stdlib/fmri/pipeline.sio \
  stdlib/fmri/pipeline_real.sio \
  stdlib/fmri/rt_exgaussian.sio \
  benchmarks/fmri/ds000102_s3_exgaussian_eval.sio
do
  echo "[s1-s3-gate] >>> check $mod"
  "$SOUC_BIN" check "$mod" >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; exit 1; }
done

run_pass_capture() {
  local label="$1"
  local src="$2"
  local marker="$3"
  local out_file="$4"
  echo "[s1-s3-gate] >>> $label ($src)"
  "$SOUC_BIN" check "$src" >"$TMP_DIR/${label}_check.log" 2>&1 || { cat "$TMP_DIR/${label}_check.log" >&2; exit 1; }
  "$SOUC_BIN" run "$src" >"$out_file" 2>&1 || { cat "$out_file" >&2; exit 1; }
  if ! grep -q "$marker" "$out_file"; then
    cat "$out_file" >&2
    echo "[s1-s3-gate] FAIL: $label missing marker $marker" >&2
    exit 1
  fi
  echo "[s1-s3-gate] <<< $label PASS"
}

run_pass_capture "fmri_connectivity_e2e" "tests/stdlib/fmri/test_connectivity_e2e.sio" "FMRI_CONNECTIVITY_E2E_OK" "$TMP_DIR/conn.out"
run_pass_capture "fmri_pipeline_real_e2e" "tests/stdlib/fmri/test_pipeline_real_e2e.sio" "SCIENCE_FMRI_OK" "$TMP_DIR/pr.out"
run_pass_capture "s1_dct_pearson_e2e" "tests/stdlib/fmri/test_s1_dct_pearson_e2e.sio" "S1_DCT_PEARSON_E2E_OK" "$TMP_DIR/s1.out"
run_pass_capture "s3_exgaussian_e2e" "tests/stdlib/fmri/test_s3_exgaussian_e2e.sio" "S3_EXGAUSSIAN_E2E_OK" "$TMP_DIR/s3.out"

run_twin() {
  local name="$1"
  local cpp_src="$2"
  local sio_out="$3"
  local marker="$4"
  local bin=""
  if command -v g++ >/dev/null 2>&1; then
    bin="$TMP_DIR/${name}"
    g++ -std=c++23 -O2 -Wall -Wextra -Werror "$cpp_src" -o "$bin"
  elif [[ -n "${SMYRNIS_TWINS_DIR:-}" && -x "${SMYRNIS_TWINS_DIR}/${name}" ]]; then
    bin="${SMYRNIS_TWINS_DIR}/${name}"
  else
    echo "[s1-s3-gate] WARN: neither g++ nor SMYRNIS_TWINS_DIR/${name} present; skipping $name" >&2
    return 0
  fi
  echo "[s1-s3-gate] >>> twin $name"
  "$bin" "$sio_out" >"$TMP_DIR/${name}.out" 2>&1 || { cat "$TMP_DIR/${name}.out" >&2; exit 1; }
  if ! grep -q "$marker" "$TMP_DIR/${name}.out"; then
    cat "$TMP_DIR/${name}.out" >&2
    echo "[s1-s3-gate] FAIL: $name missing $marker" >&2
    exit 1
  fi
  cat "$TMP_DIR/${name}.out"
  echo "[s1-s3-gate] <<< twin $name PASS"
}

run_twin "s1_dct_pearson_twin" "tests/stdlib/fmri/twins/s1_dct_pearson_twin.cpp" "$TMP_DIR/s1.out" "S1_CPP23_TWIN_PARITY_PASS"
run_twin "s3_exgaussian_twin" "tests/stdlib/fmri/twins/s3_exgaussian_twin.cpp" "$TMP_DIR/s3.out" "S3_CPP23_TWIN_PARITY_PASS"

echo "FMRI_SMYRNIS_S1_S3_GATE_PASS"
