#!/usr/bin/env bash
# Pillar VI — XorConvolution(bits, twist) + Native Madaros Zero of Encounter gate.
# Verifies native Madaros execution (zero lean_single fallback), C++23 oracle
# byte-for-byte parity, and compile-fail opacity refusal via classify_compile.sh.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/xor-zero-encounter.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[xor-zero-encounter] FAIL: $*" >&2
  exit 1
}

SIO_FILE="$ROOT_DIR/demos/year2_wave2_pillars/xor_zero_encounter_vertical.sio"
CF_FILE="$ROOT_DIR/tests/compile-fail/year2_zero_event_direct_forge.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/xor_zero/xor_zero_encounter_twin.cpp"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$SIO_FILE" \
  || fail "sounio-lint failed on $SIO_FILE"

"$ROOT_DIR/bin/souc" check "$SIO_FILE" >"$TMP_DIR/check.log" 2>&1 \
  || { cat "$TMP_DIR/check.log" >&2; fail "souc check failed on $SIO_FILE"; }

"$ROOT_DIR/bin/souc" run "$SIO_FILE" >"$TMP_DIR/sio.raw" 2>&1 \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "souc run failed on $SIO_FILE"; }

awk '/^BITS=1 /{keep=1} keep{print}' "$TMP_DIR/sio.raw" >"$TMP_DIR/sio.out"
[[ -s "$TMP_DIR/sio.out" ]] || fail "vacuous Sounio output"
grep -Fq 'XOR_ZERO_ENCOUNTER PASS' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "Sounio binary missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/twin" \
  || fail "C++23 oracle failed to compile"
"$TMP_DIR/twin" >"$TMP_DIR/cpp.out" \
  || { cat "$TMP_DIR/cpp.out" >&2; fail "C++23 oracle exited nonzero"; }
[[ -s "$TMP_DIR/cpp.out" ]] || fail "vacuous C++23 oracle output"

diff -u "$TMP_DIR/sio.out" "$TMP_DIR/cpp.out" \
  || fail "Sounio and C++23 oracle outputs differ"

# Compile-fail opacity control via shared refusal classifier.
cf_rc=0
sounio_capture_rc cf_rc "$TMP_DIR/cf.log" -- "$ROOT_DIR/bin/souc" check "$CF_FILE"
sounio_expect_refusal "$cf_rc" "$TMP_DIR/cf.log" "" 'E176' \
  || { cat "$TMP_DIR/cf.log" >&2; fail "opacity compile-fail was not properly refused: $(sounio_refusal_reason)"; }

echo "[xor-zero-encounter] PASS: bits 1..5 parity, Kulisch136 underflow, 5-tag ZeroReceipt, opacity refusal OK"
