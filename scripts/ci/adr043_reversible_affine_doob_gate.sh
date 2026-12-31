#!/usr/bin/env bash
# adr043_reversible_affine_doob_gate.sh — ADR-043 (`ξ × ν × ο`: `1A × 2-Hybrid × ο`) CI gate.
# Verifies:
#   1. All 8 pre-codegen compile-fail witnesses (E386..E389) refuse cleanly via
#      `sounio_expect_refusal` with zero artifact emission.
#   2. Positive native witnesses (`adr043_reversible_affine_and_doob_clock.sio` +
#      `adr042_closed_loop_cybernetic_triad.sio`) compile and pass natively.
#   3. 65,536-patient unified ADR-043 reversible affine + Doob closed-loop benchmark
#      (`benchmarks/gpu/adr043_64k_affine_doob_closed_loop_trial.sio --cpu-only`)
#      compiles and passes natively under Madaros.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
. "$ROOT_DIR/scripts/lib/classify_compile.sh"
gate_name "adr043_reversible_affine_doob_gate"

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

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr043-gate.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

NEG_CASES=(
  "tests/compile-fail/adr043_e386_nonreversible_affine_step.sio:E386"
  "tests/compile-fail/adr043_e386_dropped_ulp_false_falsify.sio:E386"
  "tests/compile-fail/adr043_e387_unwrap_uncontracted_dark_depot.sio:E387"
  "tests/compile-fail/adr043_e387_uncertified_dark_bounds_extract.sio:E387"
  "tests/compile-fail/adr043_e388_endogenous_if_clock_preferential_fusion.sio:E388"
  "tests/compile-fail/adr043_e388_adaptive_tdm_clock_seq_fusion.sio:E388"
  "tests/compile-fail/adr043_e389_mean_only_seal_horizon_refused.sio:E389"
  "tests/compile-fail/adr043_e389_lower_seal_tail_breached.sio:E389"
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
require_min_count "$neg_checked" 8 "compile-fail witnesses"

for pos_spec in \
  "tests/run-pass/adr043_reversible_affine_and_doob_clock.sio:ADR043_REVERSIBLE_AFFINE_DOOB_PASS:" \
  "tests/run-pass/adr042_closed_loop_cybernetic_triad.sio:ADR042_CLOSED_LOOP_CYBERNETIC_PASS:" \
  "benchmarks/gpu/adr043_64k_affine_doob_closed_loop_trial.sio:ADR043_64K_TRIAL_CPU_PASS:--cpu-only"; do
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
gate_pass "neg=${neg_checked}/8 pos=2/2 trial_cpu=1/1"
