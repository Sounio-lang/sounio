#!/usr/bin/env bash
# Pillar V — Executable Convergence Detector blind calibration gate.
# Verifies native Sounio execution matches the independent C++23 oracle
# byte-for-byte across the blind ZD4 <-> scrambled H_7 ⊔ K_1 replay,
# 1-edge sabotage falsifier, level-5 CD collapse, anti-Eurisko LLM refusal,
# and cross-domain order-dependence probe.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/convergence-detector.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[convergence-detector] FAIL: $*" >&2
  exit 1
}

SIO_FILE="$ROOT_DIR/tools/convergence/convergence_detector.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/convergence/convergence_detector_twin.cpp"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$SIO_FILE" \
  || fail "sounio-lint failed on $SIO_FILE"

"$ROOT_DIR/bin/souc" check "$SIO_FILE" >"$TMP_DIR/check.log" 2>&1 \
  || { cat "$TMP_DIR/check.log" >&2; fail "souc check failed on $SIO_FILE"; }

"$ROOT_DIR/bin/souc" run "$SIO_FILE" >"$TMP_DIR/sio.raw" 2>&1 \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "souc run failed on $SIO_FILE"; }

# Strip compiler banner lines before comparing payload output.
awk '/^ZD4_ACTIVE=/{keep=1} keep{print}' "$TMP_DIR/sio.raw" >"$TMP_DIR/sio.out"
[[ -s "$TMP_DIR/sio.out" ]] || fail "vacuous Sounio output"
grep -Fq 'CONVERGENCE_DETECTOR PASS' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "Sounio binary missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/twin" \
  || fail "C++23 oracle failed to compile"
"$TMP_DIR/twin" >"$TMP_DIR/cpp.out" \
  || { cat "$TMP_DIR/cpp.out" >&2; fail "C++23 oracle exited nonzero"; }
[[ -s "$TMP_DIR/cpp.out" ]] || fail "vacuous C++23 oracle output"

diff -u "$TMP_DIR/sio.out" "$TMP_DIR/cpp.out" \
  || fail "Sounio and C++23 oracle outputs differ"

echo "[convergence-detector] PASS: blind ZD4<->H7+K1, sabotage, L5 collapse, anti-Eurisko, cross-domain parity OK"
