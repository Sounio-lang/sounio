#!/usr/bin/env bash
# adr042_closed_loop_cybernetic_gate.sh — ADR-042 (`κ × λ × μ`: `1a2a3a`) CI gate.
# Verifies:
#   1. All 12 pre-codegen compile-fail witnesses (E381..E385) refuse cleanly via
#      `sounio_expect_refusal` with zero artifact emission.
#   2. Positive native witness (`adr042_closed_loop_cybernetic_triad.sio`) + regression witness
#      (`adr041_noncommutative_triad.sio`) compile and pass cleanly.
#   3. 65,536-patient unified ADR-042 cybernetic closed-loop benchmark
#      (`benchmarks/gpu/adr042_64k_cybernetic_closed_loop_trial.sio --cpu-only`)
#      compiles and passes natively under Madaros.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
. "$ROOT_DIR/scripts/lib/classify_compile.sh"
gate_name "adr042_closed_loop_cybernetic_gate"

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

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr042-gate.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

NEG_CASES=(
  "tests/compile-fail/hr_c8_e382_inverted_tube.sio:E382"
  "tests/compile-fail/hr_c8_e382_unknown_tube.sio:E382"
  "tests/compile-fail/hr_c8_e384_backdated.sio:E384"
  "tests/compile-fail/adr042_e381_nonreversible_primal_in_o1_adjoint.sio:E381"
  "tests/compile-fail/adr042_e381_tape_allocated_primal_in_o1_adjoint.sio:E381"
  "tests/compile-fail/adr042_e382_raw_ste_uncertified_descent_step.sio:E382"
  "tests/compile-fail/adr042_e382_clarke_zero_straddle_descent_step.sio:E382"
  "tests/compile-fail/adr042_e383_dropped_linear_refused_obligation.sio:E383"
  "tests/compile-fail/adr042_e383_mean_fallback_on_refused_dose.sio:E383"
  "tests/compile-fail/adr042_e384_wrong_mechanism_tdm_for_mendelian_tail.sio:E384"
  "tests/compile-fail/adr042_e384_post_seal_futile_prescription.sio:E384"
  "tests/compile-fail/adr042_e385_one_moment_or_aliased_syndrome_decode.sio:E385"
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
require_min_count "$neg_checked" 12 "compile-fail witnesses"

for pos_spec in \
  "tests/run-pass/adr042_closed_loop_cybernetic_triad.sio:ADR042_CLOSED_LOOP_CYBERNETIC_PASS:" \
  "tests/run-pass/adr041_noncommutative_triad.sio:ADR041_NONCOMMUTATIVE_TRIAD_PASS:" \
  "benchmarks/gpu/adr042_64k_cybernetic_closed_loop_trial.sio:ADR042_64K_TRIAL_CPU_PASS:--cpu-only"; do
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
gate_pass "neg=${neg_checked}/12 pos=2/2 trial_cpu=1/1"
