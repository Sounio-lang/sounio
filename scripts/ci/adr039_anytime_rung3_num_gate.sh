#!/usr/bin/env bash
# adr039_anytime_rung3_num_gate.sh — ADR-039 (delta + epsilon + zeta) Gate:
# Verifies:
#   1. Independent C++23 (-std=c++23 -ffp-contract=off) oracle passes:
#      - Check 1: Ville mixture supermartingale loop & arbitrary-correlation E-fusion
#      - Check 2: Pearl Rung-3 reversible abduction+intervention vs confounded observe & pop do()
#      - Check 3: Rank-1 numerical covariance floor & ADR-025 GPU-vs-WetLab allocator
#   2. Unless --twin-only, compiles and runs all 3 Sounio ADR-039 witnesses using
#      Madaros and verifies exact cross-silicon agreement on stopping-time hit counts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT_DIR"

. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "adr039_anytime_rung3_num_gate"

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

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/adr039-gate.XXXXXX")"
trap 'rm -rf -- "$TMP_DIR"' EXIT
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$TMP_DIR/zig-cache}"
export ZIG_LOCAL_CACHE_DIR="${ZIG_LOCAL_CACHE_DIR:-$TMP_DIR/zig-local-cache}"

ORACLE_SRC="docs/audit/ADR_039_ORACLES/adr039_anytime_rung3_num_oracle.cpp"
require_file "$ORACLE_SRC" "missing ADR-039 C++23 oracle: $ORACLE_SRC"
ORACLE_BIN="$TMP_DIR/adr039_oracle"
ORACLE_LOG="$TMP_DIR/oracle.log"
"${CXX_CMD[@]}" -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off "$ORACLE_SRC" -o "$ORACLE_BIN"
"$ORACLE_BIN" | tee "$ORACLE_LOG"

require_text "CHECK1_VILLE_STOPPING_PASS" "$ORACLE_LOG"
require_text "CHECK2_RUNG3_PASS exact=500/500" "$ORACLE_LOG"
require_text "CHECK3_NUMERICAL_PASS var_num=0.583333 alloc=1_2_0" "$ORACLE_LOG"
require_text "ADR039_CPP23_ORACLE_ALL_PASS" "$ORACLE_LOG"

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

W1="tests/run-pass/adr039_ville_stopping_and_efusion.sio"
W2="tests/run-pass/adr039_rung3_abduct_intervene_vs_observe.sio"
W3="tests/run-pass/adr039_numerical_source_gpu_vs_wetlab.sio"
require_file "$W1" "missing witness: $W1"
require_file "$W2" "missing witness: $W2"
require_file "$W3" "missing witness: $W3"

run_sio() {
  local src="$1" bin="$2" rc="$3" clog="$4" rlog="$5"
  gate_capture_rc "$rc" -- "$SOUC" compile "$src" -o "$bin" >"$clog" 2>&1
  require_rc_file "$rc" 0
  require_elf "$bin" "missing compiled ELF: $bin"
  chmod +x "$bin"
  "$bin" | tee "$rlog"
}

run_sio "$W1" "$TMP_DIR/w1.elf" "$TMP_DIR/w1.rc" "$TMP_DIR/w1.c.log" "$TMP_DIR/w1.run.log"
require_text "ADR039_VILLE_STOPPING_PASS" "$TMP_DIR/w1.run.log"

run_sio "$W2" "$TMP_DIR/w2.elf" "$TMP_DIR/w2.rc" "$TMP_DIR/w2.c.log" "$TMP_DIR/w2.run.log"
require_text "exact=500/500 mae_rung3=0" "$TMP_DIR/w2.run.log"
require_text "ADR039_RUNG3_ABDUCT_INTERVENE_PASS" "$TMP_DIR/w2.run.log"

run_sio "$W3" "$TMP_DIR/w3.elf" "$TMP_DIR/w3.rc" "$TMP_DIR/w3.c.log" "$TMP_DIR/w3.run.log"
require_text "alloc=1_2_0" "$TMP_DIR/w3.run.log"
require_text "ADR039_NUMERICAL_GPU_VS_WETLAB_PASS" "$TMP_DIR/w3.run.log"

# Cross-check exact adaptive stopping counts between C++23 oracle and Sounio:
cpp_naive="$(awk -F'naive_hits=' 'NF>1 {split($2,a," "); print a[1]}' "$ORACLE_LOG")"
sio_naive="$(awk -F'naive_hits=' 'NF>1 {split($2,a," "); print a[1]}' "$TMP_DIR/w1.run.log")"
cpp_ville="$(awk -F'ville_hits=' 'NF>1 {split($2,a," "); print a[1]}' "$ORACLE_LOG")"
sio_ville="$(awk -F'ville_hits=' 'NF>1 {split($2,a," "); print a[1]}' "$TMP_DIR/w1.run.log")"
require_nonempty "$cpp_naive" "missing cpp naive_hits"
require_nonempty "$sio_naive" "missing sio naive_hits"
require_nonempty "$cpp_ville" "missing cpp ville_hits"
require_nonempty "$sio_ville" "missing sio ville_hits"
[[ "$cpp_naive" == "$sio_naive" ]] || gate_fail "naive_hits mismatch: cpp=$cpp_naive sio=$sio_naive"
[[ "$cpp_ville" == "$sio_ville" ]] || gate_fail "ville_hits mismatch: cpp=$cpp_ville sio=$sio_ville"

gate_measured_yes
gate_pass "twin=pass w1_ville=pass w2_rung3=pass w3_num=pass naive_hits=${sio_naive} ville_hits=${sio_ville}"
