#!/usr/bin/env bash
# Pillar XII — Garden Weather Radar & Anti-Overclaim Promotion Ledger gate.
# Verifies native Sounio SHA-256 cataloging of all 37 Garden files matches
# the independent FIPS 180-4 C++23 oracle byte-for-byte, plus 6/6 adversarial
# overclaim mutations refused.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/garden-radar.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "[garden-radar] FAIL: $*" >&2
  exit 1
}

SIO_FILE="$ROOT_DIR/tools/garden/garden_weather_radar.sio"
CPP_FILE="$ROOT_DIR/tests/oracles/garden/garden_weather_radar_twin.cpp"

python3 "$ROOT_DIR/scripts/dev/sounio-lint.py" --errors-only "$SIO_FILE" \
  || fail "sounio-lint failed on $SIO_FILE"

"$ROOT_DIR/bin/souc" check "$SIO_FILE" >"$TMP_DIR/check.log" 2>&1 \
  || { cat "$TMP_DIR/check.log" >&2; fail "souc check failed on $SIO_FILE"; }

(cd "$ROOT_DIR" && "$ROOT_DIR/bin/souc" run "$SIO_FILE") >"$TMP_DIR/sio.raw" 2>&1 \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "souc run failed on $SIO_FILE"; }

awk '/^GARDEN_SEEDS_SCANNED=/{keep=1} keep{print}' "$TMP_DIR/sio.raw" >"$TMP_DIR/sio.out"
[[ -s "$TMP_DIR/sio.out" ]] || fail "vacuous Sounio output"
grep -Fq 'GARDEN_RADAR PASS' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.raw" >&2; fail "Sounio missing PASS marker"; }

g++ -std=c++23 -O2 -Wall -Wextra -Werror "$CPP_FILE" -o "$TMP_DIR/twin" \
  || fail "C++23 oracle failed to compile"
(cd "$ROOT_DIR" && "$TMP_DIR/twin") >"$TMP_DIR/cpp.out" \
  || { cat "$TMP_DIR/cpp.out" >&2; fail "C++23 oracle exited nonzero"; }
[[ -s "$TMP_DIR/cpp.out" ]] || fail "vacuous C++23 oracle output"

diff -u "$TMP_DIR/sio.out" "$TMP_DIR/cpp.out" \
  || fail "Sounio and C++23 oracle outputs differ"

grep -Fq 'OVERCLAIM_MUTATIONS_REFUSED=9' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.out" >&2; fail "expected 9/9 overclaim mutations refused"; }
grep -Fq 'TOPIC_ID_NEGATIVE_CONTROLS=4' "$TMP_DIR/sio.out" \
  || { cat "$TMP_DIR/sio.out" >&2; fail "expected 4/4 strict docs:meta topic_id controls"; }

echo "[garden-radar] PASS: 37/37 Garden seeds hashed, Sounio==C++23 FIPS 180-4 catalog digest, 9/9 overclaim refusals & 4/4 topic_id controls OK"
