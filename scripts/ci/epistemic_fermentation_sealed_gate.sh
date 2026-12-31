#!/usr/bin/env bash
# Pillar VII — Generic PathKnowledge<T, P> & HMAC-SHA256 Epistemic Fermentation gate.
# Verifies:
#   1. Native Madaros execution on datasets/san_real_patient/processed.cleveland.data (N=303)
#   2. Byte-for-byte parity with independent FIPS 180-4 / RFC 2104 C++23 oracle
#   3. Wrong-path-argument refusal (ModelImputed -> DirectAssay consumer) via classify_compile.sh
#   4. Private-seal forgery refusal (direct PathKnowledge literal construction) via classify_compile.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT_DIR/scripts/lib/classify_compile.sh"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/epistemic-fermentation.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[epistemic-fermentation] FAIL: $*" >&2
  exit 1
}

AUTH_FILE="$ROOT_DIR/demos/year2_wave2_pillars/fermentation_authority.sio"
SIO_FILE="$ROOT_DIR/demos/year2_wave2_pillars/epistemic_fermentation_clinical.sio"
DATA_FILE="$ROOT_DIR/datasets/san_real_patient/processed.cleveland.data"
CF_WRONG="$ROOT_DIR/demos/year2_wave2_pillars/compile_fail/year2_fermentation_wrong_path_arg.sio"
CF_FORGE="$ROOT_DIR/demos/year2_wave2_pillars/compile_fail/year2_fermentation_forge_private_seal.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/fermentation/epistemic_fermentation_twin.cpp"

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

awk '/^CLEVELAND_ROWS=/{keep=1} keep{print}' "$TMP_DIR/sio.raw" >"$TMP_DIR/sio.out"
[[ -s "$TMP_DIR/sio.out" ]] || fail "vacuous Sounio output"
grep -Fq 'EPISTEMIC_FERMENTATION PASS' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "Sounio binary missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/twin" \
  || fail "C++23 oracle failed to compile"
"$TMP_DIR/twin" "$DATA_FILE" >"$TMP_DIR/cpp.out" \
  || { cat "$TMP_DIR/cpp.out" >&2; fail "C++23 oracle exited nonzero"; }
[[ -s "$TMP_DIR/cpp.out" ]] || fail "vacuous C++23 oracle output"

diff -u "$TMP_DIR/sio.out" "$TMP_DIR/cpp.out" \
  || fail "Sounio and C++23 oracle outputs differ"

# Stage authority module beside compile-fail fixtures so resolution succeeds
# and refusal comes strictly from the type/privacy checker (never missing file).
cp "$AUTH_FILE" "$TMP_DIR/fermentation_authority.sio"
cp "$CF_WRONG" "$TMP_DIR/year2_fermentation_wrong_path_arg.sio"
cp "$CF_FORGE" "$TMP_DIR/year2_fermentation_forge_private_seal.sio"

cf1_rc=0
sounio_capture_rc cf1_rc "$TMP_DIR/cf1.log" -- "$ROOT_DIR/bin/souc" check "$TMP_DIR/year2_fermentation_wrong_path_arg.sio"
sounio_expect_refusal "$cf1_rc" "$TMP_DIR/cf1.log" "" 'E009' \
  || { cat "$TMP_DIR/cf1.log" >&2; fail "wrong-path compile-fail was not refused cleanly: $(sounio_refusal_reason)"; }

cf2_rc=0
sounio_capture_rc cf2_rc "$TMP_DIR/cf2.log" -- "$ROOT_DIR/bin/souc" check "$TMP_DIR/year2_fermentation_forge_private_seal.sio"
sounio_expect_refusal "$cf2_rc" "$TMP_DIR/cf2.log" "" 'E176' \
  || { cat "$TMP_DIR/cf2.log" >&2; fail "forge-seal compile-fail was not refused cleanly: $(sounio_refusal_reason)"; }

echo "[epistemic-fermentation] PASS: N=303 Cleveland HMAC-SHA256 parity, wrong-path & private-seal refusals OK"
