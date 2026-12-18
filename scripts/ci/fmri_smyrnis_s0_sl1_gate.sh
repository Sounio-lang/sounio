#!/usr/bin/env bash
# ADR-036 Stations S0 + S-L1 verification gate.
# Verifies:
#   S0: Honest fMRI fixture/FD e2e test (no literal SCIENCE_METRIC fmri tautology)
#       and labelled synthetic r inputs in benchmarks/fmri/causal_connectivity.sio.
#   S-L1: cov_new(n) refuses loudly (panic) for n < 1 or n > 24, and all
#         transitive callers propagate `with Panic` cleanly.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "== ADR-036 S0 + S-L1 Gate =="

# S0 structural honesty checks
if grep -qE 'run_fmri_pipeline_gate|fmri_emit_science_metric' "$ROOT_DIR/stdlib/fmri/pipeline_real.sio"; then
  echo "[s0-sl1-gate] FAIL: tautological fmri gate symbol still present in stdlib/fmri/pipeline_real.sio" >&2
  exit 1
fi

python3 - "$ROOT_DIR/tests/fixtures/fmri/pipeline_golden.v1.json" <<'PY'
import json
import pathlib
import sys

obj = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if "fmri" in obj:
    raise SystemExit("FAIL: fmri block still present in pipeline_golden.v1.json")
if "darwin_pbpk" not in obj:
    raise SystemExit("FAIL: darwin_pbpk block missing from pipeline_golden.v1.json")
PY

run_pass_case() {
  local label="$1"
  local src="$2"
  local marker="$3"
  local log="$TMP_DIR/${label}.log"
  echo "[s0-sl1-gate] >>> $label ($src)"
  if ! "$SOUC_BIN" check "$src" >"$log" 2>&1; then
    cat "$log" >&2
    echo "[s0-sl1-gate] FAIL: $label check failed" >&2
    exit 1
  fi
  if ! "$SOUC_BIN" run "$src" >>"$log" 2>&1; then
    cat "$log" >&2
    echo "[s0-sl1-gate] FAIL: $label run failed" >&2
    exit 1
  fi
  if ! grep -q "$marker" "$log"; then
    cat "$log" >&2
    echo "[s0-sl1-gate] FAIL: $label missing marker $marker" >&2
    exit 1
  fi
  echo "[s0-sl1-gate] <<< $label PASS"
}

run_fail_witness() {
  local label="$1"
  local src="$2"
  local forbidden_msg="$3"
  local log="$TMP_DIR/${label}.log"
  local run_log="$TMP_DIR/${label}_run.log"
  local elf="$TMP_DIR/${label}.elf"
  echo "[s0-sl1-gate] >>> $label ($src)"
  if ! "$SOUC_BIN" check "$src" >"$log" 2>&1; then
    cat "$log" >&2
    echo "[s0-sl1-gate] FAIL: $label check failed" >&2
    exit 1
  fi
  if ! "$SOUC_BIN" compile "$src" -o "$elf" >>"$log" 2>&1; then
    cat "$log" >&2
    echo "[s0-sl1-gate] FAIL: $label compile failed" >&2
    exit 1
  fi
  chmod +x "$elf"
  set +e
  "$elf" >"$run_log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne 1 ]]; then
    cat "$run_log" >&2
    echo "[s0-sl1-gate] FAIL: $label exited $rc (expected panic rc=1)" >&2
    exit 1
  fi
  if grep -q "$forbidden_msg" "$run_log"; then
    cat "$run_log" >&2
    echo "[s0-sl1-gate] FAIL: $label silently clamped ($forbidden_msg)" >&2
    exit 1
  fi
  echo "[s0-sl1-gate] <<< $label PASS (refused by panic rc=$rc)"
}

# Self-check refusal discriminator: ordinary exit and SIGSEGV must not match panic rc=1.
printf '#!/bin/sh\nexit 7\n' > "$TMP_DIR/sab_exit7.sh" && chmod +x "$TMP_DIR/sab_exit7.sh"
set +e; "$TMP_DIR/sab_exit7.sh" >/dev/null 2>&1; _sab_rc=$?; set -e
if [[ $_sab_rc -eq 1 ]]; then echo "[s0-sl1-gate] FAIL: self-check exit 7 returned 1" >&2; exit 1; fi
printf '#!/bin/sh\nkill -SEGV $$\n' > "$TMP_DIR/sab_segv.sh" && chmod +x "$TMP_DIR/sab_segv.sh"
set +e; "$TMP_DIR/sab_segv.sh" >/dev/null 2>&1; _sab_rc=$?; set -e
if [[ $_sab_rc -eq 1 ]]; then echo "[s0-sl1-gate] FAIL: self-check SIGSEGV returned 1" >&2; exit 1; fi

# S0 checks
run_pass_case "fmri_e2e_honest" "tests/stdlib/fmri/test_pipeline_real_e2e.sio" "SCIENCE_FMRI_OK"
if grep -q "SCIENCE_METRIC fmri" "$TMP_DIR/fmri_e2e_honest.log"; then
  echo "[s0-sl1-gate] FAIL: test_pipeline_real_e2e still emits SCIENCE_METRIC fmri" >&2
  exit 1
fi
"$SOUC_BIN" check "benchmarks/fmri/causal_connectivity.sio" >"$TMP_DIR/causal_check.log" 2>&1
echo "[s0-sl1-gate] <<< causal_connectivity check PASS"

# S-L1 checks (positive + transitive callers + negative refusal witnesses)
run_pass_case "cov_stdlib" "tests/stdlib/epistemic/test_covariance_stdlib.sio" "COVARIANCE_STDLIB_OK"
run_pass_case "cov_deep_stdlib" "tests/stdlib/epistemic/test_covariance_deep_stdlib.sio" "COVARIANCE_DEEP_STDLIB_OK"
run_pass_case "gum_s1_stdlib" "tests/stdlib/epistemic/test_gum_supplement1_stdlib.sio" "GUM_SUPPLEMENT1_STDLIB_OK"
run_pass_case "cov_valid_24" "tests/run-pass/epistemic_cov_valid_24.sio" "COVARIANCE_VALID_24_OK"

run_fail_witness "cov_overflow_25" "tests/run-fail/epistemic_cov_overflow_25.sio" "UNEXPECTED_CLAMP_25"
run_fail_witness "cov_underflow_0" "tests/run-fail/epistemic_cov_underflow_0.sio" "UNEXPECTED_CLAMP_0"

echo "FMRI_SMYRNIS_S0_SL1_GATE_PASS"
