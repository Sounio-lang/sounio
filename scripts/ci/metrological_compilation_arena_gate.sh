#!/usr/bin/env bash
# Pillar X — Hostile-Reviewer Metrological Compilation Arena gate.
# Verifies:
#   1. Native Madaros execution matches independent C++23 oracle byte-for-byte
#   2. UnauditedRaw -> AuditedGate refusal (error[E009]) via classify_compile.sh
#   3. Direct MetrologicalBudget forgery refusal (error[E176]) via classify_compile.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/metrological-arena.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[metrological-arena] FAIL: $*" >&2
  exit 1
}

AUTH_FILE="$ROOT_DIR/demos/year2_wave3_pillars/metrology_authority.sio"
SIO_FILE="$ROOT_DIR/demos/year2_wave3_pillars/metrological_compilation_arena.sio"
CF_WRONG="$ROOT_DIR/demos/year2_wave3_pillars/compile_fail/year2_metrology_unaudited_collapse.sio"
CF_FORGE="$ROOT_DIR/demos/year2_wave3_pillars/compile_fail/year2_metrology_forge_private_budget.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/metrology/metrological_compilation_arena_twin.cpp"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$AUTH_FILE" \
  || fail "sounio-lint failed on $AUTH_FILE"
python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$SIO_FILE" \
  || fail "sounio-lint failed on $SIO_FILE"

"$ROOT_DIR/bin/souc" check "$AUTH_FILE" >"$TMP_DIR/auth.log" 2>&1 \
  || { cat "$TMP_DIR/auth.log" >&2; fail "souc check failed on $AUTH_FILE"; }
"$ROOT_DIR/bin/souc" check "$SIO_FILE" >"$TMP_DIR/check.log" 2>&1 \
  || { cat "$TMP_DIR/check.log" >&2; fail "souc check failed on $SIO_FILE"; }

(cd "$ROOT_DIR" && "$ROOT_DIR/bin/souc" run "$SIO_FILE") >"$TMP_DIR/sio.raw" 2>&1 \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "souc run failed on $SIO_FILE"; }

awk '/^PBPK_POINT_EST=/{keep=1} keep{print}' "$TMP_DIR/sio.raw" >"$TMP_DIR/sio.out"
[[ -s "$TMP_DIR/sio.out" ]] || fail "vacuous Sounio output"
grep -Fq 'METROLOGICAL_ARENA PASS' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "Sounio missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/twin" \
  || fail "C++23 oracle failed to compile"
"$TMP_DIR/twin" >"$TMP_DIR/cpp.out" \
  || { cat "$TMP_DIR/cpp.out" >&2; fail "C++23 oracle exited nonzero"; }
[[ -s "$TMP_DIR/cpp.out" ]] || fail "vacuous C++23 oracle output"

diff -u "$TMP_DIR/sio.out" "$TMP_DIR/cpp.out" \
  || fail "Sounio and C++23 oracle outputs differ"

cp "$AUTH_FILE" "$TMP_DIR/metrology_authority.sio"
cp "$CF_WRONG" "$TMP_DIR/year2_metrology_unaudited_collapse.sio"
cp "$CF_FORGE" "$TMP_DIR/year2_metrology_forge_private_budget.sio"

cf1_rc=0
sounio_capture_rc cf1_rc "$TMP_DIR/cf1.log" -- "$ROOT_DIR/bin/souc" check "$TMP_DIR/year2_metrology_unaudited_collapse.sio"
sounio_expect_refusal "$cf1_rc" "$TMP_DIR/cf1.log" "" 'E009' \
  || { cat "$TMP_DIR/cf1.log" >&2; fail "unaudited collapse was not refused cleanly: $(sounio_refusal_reason)"; }

cf2_rc=0
sounio_capture_rc cf2_rc "$TMP_DIR/cf2.log" -- "$ROOT_DIR/bin/souc" check "$TMP_DIR/year2_metrology_forge_private_budget.sio"
sounio_expect_refusal "$cf2_rc" "$TMP_DIR/cf2.log" "" 'E176' \
  || { cat "$TMP_DIR/cf2.log" >&2; fail "private budget forgery was not refused cleanly: $(sounio_refusal_reason)"; }

echo "[metrological-arena] PASS: 4-paradigm separation, covariance flip, E009/E176 refusals OK"
