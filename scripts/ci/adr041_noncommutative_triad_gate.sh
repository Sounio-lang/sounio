#!/usr/bin/env bash
# adr041_noncommutative_triad_gate.sh — ADR-041 (`η × θ × ι`) CI gate.
# Verifies:
#   1. All 9 pre-codegen compile-fail witnesses (E375..E379) refuse cleanly via
#      `sounio_expect_refusal` with zero artifact emission.
#   2. Positive native witness (`adr041_noncommutative_triad.sio`) + regression witness
#      (`adr040_native_selective_anytime_rung3.sio`) compile and pass cleanly.
#   3. 65,536-patient unified ADR-041 cohort benchmark
#      (`benchmarks/gpu/adr041_64k_noncommutative_triad_trial.sio --cpu-only`)
#      compiles and passes natively under Madaros.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
. "$ROOT_DIR/scripts/lib/classify_compile.sh"
gate_name "adr041_noncommutative_triad_gate"

REQUIRE_PASS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-pass) REQUIRE_PASS=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
MADAROS_STACK_KB="${MADAROS_STACK_KB:-524288}"
if [[ "$MADAROS_STACK_KB" == "0" ]]; then
  ulimit -s unlimited 2>/dev/null || true
else
  ulimit -s "$MADAROS_STACK_KB" 2>/dev/null || true
fi

SOUC=""
for cand in "${MADAROS_RAW_BIN:-}" "${SOUNIO_MADAROS_BIN:-}" "$ROOT_DIR/bin/madaros" "$ROOT_DIR/bin/souc"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    SOUC="$cand"
    break
  fi
done
if [[ -z "$SOUC" ]]; then
  if [[ "$REQUIRE_PASS" -eq 1 ]]; then
    gate_fail "no Madaros compiler binary available (--require-pass set)"
  fi
  gate_skip "no Madaros compiler binary available"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr041-gate.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

NEG_CASES=(
  "tests/compile-fail/hr_c8_e379_literal.sio:E379"
  "tests/compile-fail/hr_c8_e379_unrelated.sio:E379"
  "tests/compile-fail/adr041_e375_transitive_collider_chain_abduction.sio:E375"
  "tests/compile-fail/adr041_e375_escaped_dropped_mediator_pair.sio:E375"
  "tests/compile-fail/adr041_e376_nonlinear_over_collapsed_group_het.sio:E376"
  "tests/compile-fail/adr041_e377_ecological_pop_mean_individual_decide.sio:E377"
  "tests/compile-fail/adr041_e377_gaussian_tail_on_mendelian_mixture.sio:E377"
  "tests/compile-fail/adr041_e378_post_fold_reopened_patient_group.sio:E378"
  "tests/compile-fail/adr041_e379_sub_ulp_qscale_forensic_deadzone.sio:E379"
)

neg_checked=0
for spec in "${NEG_CASES[@]}"; do
  src="${spec%%:*}"
  code="${spec#*:}"
  require_file "$src" "missing compile-fail witness: $src"
  tag="$(basename "$src" .sio)"
  bin="$TMP_DIR/${tag}.elf"
  log="$TMP_DIR/${tag}.log"
  rc_val=0
  "$SOUC" compile "$src" -o "$bin" >"$log" 2>&1 || rc_val=$?
  sounio_expect_refusal "$rc_val" "$log" "$bin" "$code" || {
    cat "$log" >&2 || true
    gate_fail "$src did not refuse with $code: $(sounio_refusal_reason)"
  }
  echo "PASS [$tag] refused pre-codegen with error[$code]"
  neg_checked=$((neg_checked + 1))
done
require_min_count "$neg_checked" 9 "compile-fail witnesses"

for pos_spec in \
  "tests/run-pass/adr041_noncommutative_triad.sio:ADR041_NONCOMMUTATIVE_TRIAD_PASS:" \
  "tests/run-pass/adr040_native_selective_anytime_rung3.sio:ADR040_NATIVE_EPISTEMIC_PASS:" \
  "benchmarks/gpu/adr041_64k_noncommutative_triad_trial.sio:ADR041_64K_TRIAL_CPU_PASS:--cpu-only"; do
  IFS=':' read -r pos_src pos_pat pos_args <<< "$pos_spec"
  require_file "$pos_src" "missing positive witness: $pos_src"
  tag="$(basename "$pos_src" .sio)"
  pos_bin="$TMP_DIR/${tag}.elf"
  pos_log="$TMP_DIR/${tag}.compile.log"
  pos_rc="$TMP_DIR/${tag}.compile.rc"
  gate_capture_rc "$pos_rc" -- "$SOUC" compile "$pos_src" -o "$pos_bin" >"$pos_log" 2>&1
  if [[ "$(cat "$pos_rc" 2>/dev/null || echo 1)" -ne 0 ]]; then
    cat "$pos_log" >&2 || true
  fi
  require_rc_file "$pos_rc" 0
  require_elf "$pos_bin" "positive witness $pos_src did not emit valid ELF"
  chmod +x "$pos_bin"

  run_out="$TMP_DIR/${tag}.run.log"
  run_rc="$TMP_DIR/${tag}.run.rc"
  if [[ -n "$pos_args" ]]; then
    gate_capture_rc "$run_rc" -- "$pos_bin" "$pos_args" >"$run_out" 2>&1
  else
    gate_capture_rc "$run_rc" -- "$pos_bin" >"$run_out" 2>&1
  fi
  cat "$run_out"
  require_rc_file "$run_rc" 0
  require_text "$pos_pat" "$run_out"
  echo "PASS [$tag] verified"
done

gate_measured_yes
gate_pass "neg=${neg_checked}/9 pos=2/2 trial_cpu=1/1"
