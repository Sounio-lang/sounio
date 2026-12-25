#!/usr/bin/env bash
# adr037_reversible_calculus_gate.sh — ADR-037 (SC_rev) Reversible & Counterfactual Core gate.
# Verifies:
#   1. All 6 static refusal witnesses (E355..E359) fail before codegen with exact diagnostics.
#   2. Single-source reversible PK + qlift_rn + O(1) counterfactual clinical witness
#      compiles to a native ELF and runs cleanly to PASS.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "adr037_reversible_calculus_gate"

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

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr037-gate.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

NEG_FILES=(
  "tests/compile-fail/adr037_e355_landauer_erasure.sio:error[E355]"
  "tests/compile-fail/adr037_e356_self_aliasing_shear.sio:error[E356]"
  "tests/compile-fail/hr_c8_e357_wrong_inverse_guard.sio:error[E357]"
  "tests/compile-fail/adr037_e357_unguarded_branch_join.sio:error[E357]"
  "tests/compile-fail/adr037_e358_lossy_f64_target.sio:error[E358]"
  "tests/compile-fail/adr037_e359_irrevocable_seal_rollback.sio:error[E359]"
)

neg_checked=0
for spec in "${NEG_FILES[@]}"; do
  src="${spec%%:*}"
  pat="${spec#*:}"
  require_file "$src" "missing compile-fail witness: $src"
  tag="$(basename "$src" .sio)"
  out_bin="$TMP_DIR/$tag.elf"
  log="$TMP_DIR/$tag.log"
  rc_file="$TMP_DIR/$tag.rc"
  rm -f "$out_bin"
  gate_capture_rc "$rc_file" -- "$SOUC" compile "$src" -o "$out_bin" >"$log" 2>&1
  require_nonempty_file "$rc_file"
  rc_val="$(cat "$rc_file")"
  require_nonempty "$rc_val" "compile rc empty for $src"
  if [[ "$rc_val" == "0" ]]; then
    cat "$log" >&2 || true
    gate_fail "$src compiled with rc=0 (expected $pat refusal before codegen)"
  fi
  if [[ -e "$out_bin" ]]; then
    gate_fail "$src emitted binary $out_bin despite $pat refusal"
  fi
  hits="$(count_matches "$pat" "$log" --fixed)"
  require_min_count "$hits" 1 "$pat matches in $log"
  echo "PASS [$tag] refused pre-codegen with $pat (hits=$hits rc=$rc_val)"
  neg_checked=$((neg_checked + 1))
done
require_min_count "$neg_checked" 6 "compile-fail witnesses"

POS_SRC="tests/run-pass/adr037_reversible_counterfactual_clinical.sio"
require_file "$POS_SRC" "missing positive witness: $POS_SRC"
POS_BIN="$TMP_DIR/adr037_clinical.elf"
POS_LOG="$TMP_DIR/adr037_clinical.compile.log"
POS_RC="$TMP_DIR/adr037_clinical.compile.rc"
gate_capture_rc "$POS_RC" -- "$SOUC" compile "$POS_SRC" -o "$POS_BIN" >"$POS_LOG" 2>&1
require_rc_file "$POS_RC" 0
require_elf "$POS_BIN" "positive witness did not produce a valid ELF"
chmod +x "$POS_BIN"

RUN_OUT="$TMP_DIR/adr037_clinical.run.log"
RUN_RC="$TMP_DIR/adr037_clinical.run.rc"
gate_capture_rc "$RUN_RC" -- "$POS_BIN" >"$RUN_OUT" 2>&1
if [[ -s "$RUN_OUT" ]]; then
  cat "$RUN_OUT"
fi
require_rc_file "$RUN_RC" 0
require_text "ADR037_CLINICAL_COUNTERFACTUAL PASS" "$RUN_OUT"
echo "PASS [adr037_reversible_counterfactual_clinical] verified"

gate_measured_yes
gate_pass "neg=${neg_checked}/6 pos=1/1"
