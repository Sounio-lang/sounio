#!/usr/bin/env bash
# adr038_selective_inference_gate.sh — ADR-038 (alpha x gamma + beta) Gate:
# Verifies:
#   1. Independent C++23 (-std=c++23 -ffp-contract=off) oracle passes Check 1
#      (adrCov col-space / QC orthogonality), Check 2 (8,000-trial Winner's Curse
#      pivot & QC bias), and Check 3 (6-step reversible affine vs Moore tube).
#   2. Unless --twin-only, compiles and runs both Sounio ADR-038 witnesses using
#      Madaros, and enforces bit-exact / numerical parity against the C++23 oracle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "adr038_selective_inference_gate"

MODE="full"
case "${1:-}" in
  --twin-only) MODE="twin-only" ;;
  --require-pass|"") MODE="full" ;;
  *) gate_fail "usage: $0 [--twin-only | --require-pass]" ;;
esac

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
MADAROS_STACK_KB="${MADAROS_STACK_KB:-524288}"
if [[ "$MADAROS_STACK_KB" == "0" ]]; then
  ulimit -s unlimited 2>/dev/null || true
else
  ulimit -s "$MADAROS_STACK_KB" 2>/dev/null || true
fi

CXX_CMD=()
if [[ -n "${CXX:-}" ]]; then
  read -r -a CXX_CMD <<< "${CXX}"
elif command -v g++ >/dev/null 2>&1; then
  CXX_CMD=(g++)
elif [[ -x "/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig" ]]; then
  CXX_CMD=("/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig" "c++")
else
  gate_fail "no C++23 compiler available"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr038-gate.XXXXXX")"
trap 'rm -rf -- "$TMP_DIR"' EXIT
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$TMP_DIR/zig-cache}"
export ZIG_LOCAL_CACHE_DIR="${ZIG_LOCAL_CACHE_DIR:-$TMP_DIR/zig-local-cache}"

ORACLE_SRC="docs/audit/ADR_038_ORACLES/adr038_selective_gls_oracle.cpp"
require_file "$ORACLE_SRC" "missing ADR-038 C++23 oracle: $ORACLE_SRC"
ORACLE_BIN="$TMP_DIR/adr038_oracle"
ORACLE_LOG="$TMP_DIR/oracle.log"
"${CXX_CMD[@]}" -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off "$ORACLE_SRC" -o "$ORACLE_BIN"
"$ORACLE_BIN" | tee "$ORACLE_LOG"

require_text "CHECK1_COLSPACE_QC_PASS var_gls=0.333333 var_seq=0.500000 cov_qc_joint=0.000000 cov_qc_seq=-0.500000 lee_c1=1.000000" "$ORACLE_LOG"
require_text "CHECK2_WINNERS_CURSE_PASS" "$ORACLE_LOG"
require_text "CHECK3_AFFINE_TUBE_PASS affine_d3_disjoint=1 moore_d3_overlap=1 af_bt_day0=1000 moore_d3_w=1772096 af_d3_w=416" "$ORACLE_LOG"
require_text "ADR038_CPP23_ORACLE_ALL_PASS" "$ORACLE_LOG"

if [[ "$MODE" == "twin-only" ]]; then
  gate_measured_yes
  gate_pass "twin_only=pass"
  exit 0
fi

SOUC=""
for cand in "${MADAROS_RAW_BIN:-}" "${SOUNIO_MADAROS_BIN:-}" "$ROOT_DIR/bin/madaros" "$ROOT_DIR/bin/souc"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    SOUC="$cand"
    break
  fi
done
[[ -n "$SOUC" ]] || gate_fail "no Madaros compiler binary available"

W1="tests/run-pass/adr038_selective_gls_and_colspace_qc.sio"
W2="tests/run-pass/adr038_reversible_affine_reachability_tube.sio"
require_file "$W1" "missing witness: $W1"
require_file "$W2" "missing witness: $W2"

B1="$TMP_DIR/w1.elf"
B2="$TMP_DIR/w2.elf"
RC1="$TMP_DIR/w1.rc"
RC2="$TMP_DIR/w2.rc"
gate_capture_rc "$RC1" -- "$SOUC" compile "$W1" -o "$B1" >"$TMP_DIR/w1.c.log" 2>&1
require_rc_file "$RC1" 0
require_elf "$B1" "w1 ELF missing"
chmod +x "$B1"
"$B1" | tee "$TMP_DIR/w1.run.log"
require_text "ADR038_SELECTIVE_GLS_COLSPACE_PASS" "$TMP_DIR/w1.run.log"

gate_capture_rc "$RC2" -- "$SOUC" compile "$W2" -o "$B2" >"$TMP_DIR/w2.c.log" 2>&1
require_rc_file "$RC2" 0
require_elf "$B2" "w2 ELF missing"
chmod +x "$B2"
"$B2" | tee "$TMP_DIR/w2.run.log"
require_text "true_contained=7/7 bt_day0=1000 affine_d3_disjoint=1 moore_d3_overlap=1 moore_d3_w=1772096 af_d3_w=416" "$TMP_DIR/w2.run.log"
require_text "ADR038_REVERSIBLE_AFFINE_TUBE_PASS" "$TMP_DIR/w2.run.log"

# Cross-check exact cohort metrics between Sounio and C++23 oracle:
cpp_kept="$(awk -F'kept=' 'NF>1 {split($2,a," "); print a[1]}' "$ORACLE_LOG")"
sio_kept="$(awk -F'kept=' 'NF>1 {split($2,a," "); print a[1]}' "$TMP_DIR/w1.run.log")"
[[ "$cpp_kept" == "$sio_kept" ]] || gate_fail "cohort survivor count mismatch: cpp=$cpp_kept sio=$sio_kept"

gate_measured_yes
gate_pass "twin=pass w1_colspace_wc=pass w2_affine_tube=pass kept=${sio_kept}"
