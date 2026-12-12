#!/usr/bin/env bash
# adr037_r5_clinical_counterfactual_gate.sh — ADR-037 Station R5 gate.
# Verifies:
#   1. Post-necrosis E355 refusal witness fails pre-codegen with error[E355].
#   2. 30-day circ28 x PLGA x CYP3A4 x 32D Pathion counterfactual witness
#      compiles and runs cleanly (k_crit, k_evsi, Chong-Mori, 32/32 restore).
#   3. 4,096-patient cohort CPU oracle compiles and passes with 0 leaks.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "adr037_r5_clinical_counterfactual_gate"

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

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr037-r5-gate.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

NEG_SRC="tests/compile-fail/adr037_r5_e355_post_necrosis_guard.sio"
require_file "$NEG_SRC" "missing E355 witness: $NEG_SRC"
NEG_BIN="$TMP_DIR/r5_e355.elf"
NEG_LOG="$TMP_DIR/r5_e355.log"
NEG_RC="$TMP_DIR/r5_e355.rc"
gate_capture_rc "$NEG_RC" -- "$SOUC" compile "$NEG_SRC" -o "$NEG_BIN" >"$NEG_LOG" 2>&1
rc_val="$(cat "$NEG_RC")"
if [[ "$rc_val" == "0" || -e "$NEG_BIN" ]]; then
  cat "$NEG_LOG" >&2 || true
  gate_fail "$NEG_SRC was not refused pre-codegen"
fi
hits="$(count_matches "error[E355]" "$NEG_LOG" --fixed)"
require_min_count "$hits" 1 "error[E355] in $NEG_LOG"
echo "PASS [adr037_r5_e355_post_necrosis_guard] refused pre-codegen with error[E355]"

POS_SRC="tests/run-pass/adr037_r5_circ28_pathion_counterfactual.sio"
require_file "$POS_SRC" "missing R5 clinical showcase: $POS_SRC"
POS_BIN="$TMP_DIR/r5_clinical.elf"
POS_LOG="$TMP_DIR/r5_clinical.compile.log"
POS_RC="$TMP_DIR/r5_clinical.compile.rc"
gate_capture_rc "$POS_RC" -- "$SOUC" compile "$POS_SRC" -o "$POS_BIN" >"$POS_LOG" 2>&1
require_rc_file "$POS_RC" 0
require_elf "$POS_BIN" "R5 clinical showcase did not emit valid ELF"
chmod +x "$POS_BIN"
RUN_OUT="$TMP_DIR/r5_clinical.run.log"
RUN_RC="$TMP_DIR/r5_clinical.run.rc"
gate_capture_rc "$RUN_RC" -- "$POS_BIN" >"$RUN_OUT" 2>&1
cat "$RUN_OUT"
require_rc_file "$RUN_RC" 0
require_text "ADR037_R5_CLINICAL_COUNTERFACTUAL_PASS" "$RUN_OUT"
echo "PASS [adr037_r5_circ28_pathion_counterfactual] verified"

BENCH_SRC="benchmarks/gpu/adr037_r5_cohort_counterfactual.sio"
require_file "$BENCH_SRC" "missing R5 cohort benchmark: $BENCH_SRC"
BENCH_BIN="$TMP_DIR/r5_cohort.elf"
BENCH_LOG="$TMP_DIR/r5_cohort.compile.log"
BENCH_RC="$TMP_DIR/r5_cohort.compile.rc"
gate_capture_rc "$BENCH_RC" -- "$SOUC" compile "$BENCH_SRC" -o "$BENCH_BIN" >"$BENCH_LOG" 2>&1
require_rc_file "$BENCH_RC" 0
require_elf "$BENCH_BIN" "R5 cohort benchmark did not emit valid ELF"
chmod +x "$BENCH_BIN"
BENCH_OUT="$TMP_DIR/r5_cohort.run.log"
BENCH_RUN_RC="$TMP_DIR/r5_cohort.run.rc"
gate_capture_rc "$BENCH_RUN_RC" -- "$BENCH_BIN" --cpu-only >"$BENCH_OUT" 2>&1
cat "$BENCH_OUT"
require_rc_file "$BENCH_RUN_RC" 0
require_text "CPU_ONLY_PASS" "$BENCH_OUT"
echo "PASS [adr037_r5_cohort_counterfactual --cpu-only] verified"

gate_measured_yes
gate_pass "e355=1/1 r5_clinical=1/1 cohort_cpu=1/1"
