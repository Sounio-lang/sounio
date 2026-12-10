#!/usr/bin/env bash
# ADR-036 Phase 0 Complete Gate (Stations S2, S5, S6+N-28, S7, S8 + Pinned CmdStan v2.36.0 Oracle).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

CMDSTAN_DIR="${CMDSTAN_DIR:-/orangefs/training/cmdstan/cmdstan-2.36.0}"
ORACLES_DIR="${ORACLES_DIR:-/orangefs/training/cmdstan/oracles}"
if [[ -d "$CMDSTAN_DIR/stan/lib/stan_math/lib/tbb" ]]; then
  export LD_LIBRARY_PATH="$CMDSTAN_DIR/stan/lib/stan_math/lib/tbb:${LD_LIBRARY_PATH:-}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "== ADR-036 Phase 0 Complete Gate (S2 + S5 + S6/N-28 + S7 + S8 + CmdStan) =="

for mod in \
  stdlib/fmri/tabular_ingest.sio \
  stdlib/fmri/glm_families.sio \
  stdlib/fmri/errors_in_variables.sio \
  stdlib/fmri/replication.sio \
  stdlib/fmri/dcm_peb_import.sio \
  tests/stdlib/fmri/test_s2_tabular_ingest.sio \
  tests/stdlib/fmri/test_s5_glm_families.sio \
  tests/stdlib/fmri/test_s6_eiv_n28.sio \
  tests/stdlib/fmri/test_s6_n28_strict_refusal.sio \
  tests/stdlib/fmri/test_s7_replication.sio \
  tests/stdlib/fmri/test_s8_dcm_peb_import.sio \
  tests/stdlib/fmri/test_s8_peb_sl1_refusal.sio \
  benchmarks/fmri/ds000102_s6_n28_eiv_eval.sio
do
  echo "[phase0-gate] >>> check $mod"
  "$SOUC_BIN" check "$mod" >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; exit 1; }
done

run_pass_capture() {
  local label="$1"
  local src="$2"
  local marker="$3"
  local out_file="$4"
  shift 4
  echo "[phase0-gate] >>> $label ($src)"
  if [[ $# -gt 0 ]]; then
    "$SOUC_BIN" run "$src" -- "$@" >"$out_file" 2>&1 || { cat "$out_file" >&2; exit 1; }
  else
    "$SOUC_BIN" run "$src" >"$out_file" 2>&1 || { cat "$out_file" >&2; exit 1; }
  fi
  if ! grep -q "$marker" "$out_file"; then
    cat "$out_file" >&2
    echo "[phase0-gate] FAIL: $label missing marker $marker" >&2
    exit 1
  fi
  echo "[phase0-gate] <<< $label PASS"
}

# Build Sounio tests & run
run_pass_capture "s2_tabular_ingest" "tests/stdlib/fmri/test_s2_tabular_ingest.sio" "S2_TABULAR_INGEST_OK" "$TMP_DIR/s2.out"
run_pass_capture "s5_glm_families" "tests/stdlib/fmri/test_s5_glm_families.sio" "S5_GLM_FAMILIES_OK" "$TMP_DIR/s5.out"
run_pass_capture "s6_eiv_n28" "tests/stdlib/fmri/test_s6_eiv_n28.sio" "S6_EIV_N28_OK" "$TMP_DIR/s6.out"
run_pass_capture "s7_replication" "tests/stdlib/fmri/test_s7_replication.sio" "S7_REPLICATION_OK" "$TMP_DIR/s7.out"
run_pass_capture "s8_dcm_peb_import" "tests/stdlib/fmri/test_s8_dcm_peb_import.sio" "S8_DCM_PEB_IMPORT_OK" "$TMP_DIR/s8.out"

# Negative refusal witnesses (must exit non-zero)
echo "[phase0-gate] >>> negative witness test_s6_n28_strict_refusal.sio"
set +e
"$SOUC_BIN" run "tests/stdlib/fmri/test_s6_n28_strict_refusal.sio" >"$TMP_DIR/s6_ref.out" 2>&1
rc_s6_ref=$?
set -e
if [[ $rc_s6_ref -eq 0 ]]; then
  echo "[phase0-gate] FAIL: test_s6_n28_strict_refusal exited 0!" >&2
  exit 1
fi
echo "[phase0-gate] <<< s6_n28_strict_refusal exited $rc_s6_ref (expected != 0) PASS"

echo "[phase0-gate] >>> negative witness test_s8_peb_sl1_refusal.sio"
set +e
"$SOUC_BIN" run "tests/stdlib/fmri/test_s8_peb_sl1_refusal.sio" >"$TMP_DIR/s8_ref.out" 2>&1
rc_s8_ref=$?
set -e
if [[ $rc_s8_ref -eq 0 ]]; then
  echo "[phase0-gate] FAIL: test_s8_peb_sl1_refusal exited 0!" >&2
  exit 1
fi
echo "[phase0-gate] <<< s8_peb_sl1_refusal exited $rc_s8_ref (expected != 0) PASS"

# C++23 Twins
resolve_twin() {
  local name="$1"
  local src="$2"
  if command -v g++ >/dev/null 2>&1; then
    g++ -std=c++23 -O2 -Wall -Wextra -Werror "$src" -o "$TMP_DIR/$name"
    echo "$TMP_DIR/$name"
  elif [[ -n "${SMYRNIS_TWINS_DIR:-}" && -x "${SMYRNIS_TWINS_DIR}/${name}" ]]; then
    echo "${SMYRNIS_TWINS_DIR}/${name}"
  else
    echo ""
  fi
}

for spec in \
  "s5_glm_families_twin:tests/stdlib/fmri/twins/s5_glm_families_twin.cpp:$TMP_DIR/s5.out:S5_CPP23_TWIN_PARITY_PASS" \
  "s6_eiv_twin:tests/stdlib/fmri/twins/s6_eiv_twin.cpp:$TMP_DIR/s6.out:S6_CPP23_TWIN_PARITY_PASS" \
  "s7_replication_twin:tests/stdlib/fmri/twins/s7_replication_twin.cpp:$TMP_DIR/s7.out:S7_CPP23_TWIN_PARITY_PASS"
do
  IFS=':' read -r tname tsrc tout tmark <<<"$spec"
  tbin="$(resolve_twin "$tname" "$tsrc")"
  if [[ -n "$tbin" ]]; then
    echo "[phase0-gate] >>> twin $tname"
    "$tbin" "$tout" >"$TMP_DIR/${tname}.out" 2>&1 || { cat "$TMP_DIR/${tname}.out" >&2; exit 1; }
    grep -q "$tmark" "$TMP_DIR/${tname}.out" || { cat "$TMP_DIR/${tname}.out" >&2; exit 1; }
    cat "$TMP_DIR/${tname}.out"
  fi
done

# Optional 1,000,000-row S2 CSV round-trip SHA-256 parity gate (enabled by default when SMYRNIS_RUN_S2_1M=1)
if [[ "${SMYRNIS_RUN_S2_1M:-1}" == "1" ]]; then
  s2_twin="$(resolve_twin "s2_tabular_ingest_twin" "tests/stdlib/fmri/twins/s2_tabular_ingest_twin.cpp")"
  if [[ -n "$s2_twin" ]] && command -v python3 >/dev/null 2>&1; then
    echo "[phase0-gate] >>> s2 1,000,000-row round-trip SHA-256 parity gate"
    python3 - <<PY > "$TMP_DIR/in_1m.csv"
import math
print("rt_ms,bold_z,motion_fd")
for i in range(1000000):
    a = 350.0 + ((i % 997) - 498) * 0.123456789012345
    b = math.sin(i * 0.00137) * (1.0 if i % 5 else 1e-6)
    c = ((i % 71) - 35) * 1.2345678901234567e-5 if (i % 3 == 0) else (i % 100) * 0.01
    print(f"{a:.17g},{b:.17g},{c:.17g}")
PY
    "$SOUC_BIN" run "tests/stdlib/fmri/test_s2_tabular_ingest.sio" -- "$TMP_DIR/in_1m.csv" "$TMP_DIR/sio_1m.csv" >"$TMP_DIR/s2_1m.out" 2>&1 || { cat "$TMP_DIR/s2_1m.out" >&2; exit 1; }
    "$s2_twin" "$TMP_DIR/in_1m.csv" "$TMP_DIR/cpp_1m.csv" >"$TMP_DIR/s2_1m_cpp.out" 2>&1 || { cat "$TMP_DIR/s2_1m_cpp.out" >&2; exit 1; }
    sha_in="$(sha256sum "$TMP_DIR/in_1m.csv" | awk '{print $1}')"
    sha_sio="$(sha256sum "$TMP_DIR/sio_1m.csv" | awk '{print $1}')"
    sha_cpp="$(sha256sum "$TMP_DIR/cpp_1m.csv" | awk '{print $1}')"
    if [[ "$sha_in" != "$sha_sio" || "$sha_in" != "$sha_cpp" ]]; then
      echo "[phase0-gate] FAIL: S2 1M SHA-256 mismatch: in=$sha_in sio=$sha_sio cpp=$sha_cpp" >&2
      exit 1
    fi
    echo "S2_1M_ROUNDTRIP_SHA256_EXACT_MATCH sha256=$sha_in PASS"
  fi
fi

# Pinned CmdStan v2.36.0 Oracles (S3 optimizing + NUTS SD/SE, S5 optimizing, S6 latent EIV + coverage)
if [[ -x "$ORACLES_DIR/s3_exgaussian" && -x "$ORACLES_DIR/s5_gamma_log_glm" && -x "$ORACLES_DIR/s6_eiv_latent" ]]; then
  run_pass_capture "s3_exgaussian_e2e" "tests/stdlib/fmri/test_s3_exgaussian_e2e.sio" "S3_EXGAUSSIAN_E2E_OK" "$TMP_DIR/s3.out"
  echo "[phase0-gate] >>> cmdstan v2.36.0 oracle verification (S3, S5, S6)"
  python3 "$ROOT_DIR/scripts/ci/fmri_cmdstan_oracle_verify.py" \
    --s3-out "$TMP_DIR/s3.out" \
    --s5-out "$TMP_DIR/s5.out" \
    --s6-out "$TMP_DIR/s6.out" \
    --oracles-dir "$ORACLES_DIR" \
    --cmdstan-dir "$CMDSTAN_DIR" \
    --s6-coverage-reps "${CMDSTAN_S6_COV_REPS:-40}"
fi

# Real human OpenNeuro ds000102 S6 + S7 + N-28 benchmark (N=26)
if [[ -d "/orangefs/training/datasets-public/ds000102/roi_timeseries_s4" ]]; then
  run_pass_capture "ds000102_s6_n28_eiv_eval" "benchmarks/fmri/ds000102_s6_n28_eiv_eval.sio" "DS000102_S6_S7_N28_EVAL_OK" "$TMP_DIR/ds000102_s6.out"
  grep "^DS000102_" "$TMP_DIR/ds000102_s6.out"
fi

echo "FMRI_SMYRNIS_PHASE0_GATE_PASS"
