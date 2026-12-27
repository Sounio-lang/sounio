#!/usr/bin/env bash
# ADR-008: Sounio witness (tests/stdlib/algebra/test_pathion_32d_annihilator.sio)
# decides pass/fail; C++23 independent twin corroborates census, 100k
# reversibility, and zero-leakage (soft by default; set
# SOUNIO_FOREIGN_ORACLE_HARD=1 to treat twin diff as hard failure).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

COMPILER="${MADAROS_RAW_BIN:-${SOUC:-$ROOT_DIR/bin/madaros}}"
TWIN_SRC="tests/stdlib/algebra/twins/pathion_32d_twin.cpp"
SIO_SRC="tests/stdlib/algebra/test_pathion_32d_annihilator.sio"

WORK="$(mktemp -d /tmp/sounio-pathion32-gate.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "[pathion-32d-gate] FAIL: $*" >&2
  exit 1
}

echo "=== 1. Build & run Sounio witness ($SIO_SRC) ==="
"$COMPILER" build "$SIO_SRC" -o "$WORK/pathion_test.elf" >"$WORK/sio_build.log" 2>&1 || {
  cat "$WORK/sio_build.log" >&2
  fail "Sounio build failed"
}
chmod +x "$WORK/pathion_test.elf"
"$WORK/pathion_test.elf" >"$WORK/sio_run.log" 2>&1 || {
  cat "$WORK/sio_run.log" >&2
  fail "Sounio run failed"
}
cat "$WORK/sio_run.log"
grep -Fq "PATHION_32D_ANNIHILATOR_PASS" "$WORK/sio_run.log" || fail "missing pass sentinel"
grep -Fq "LEAK_NSQ=0" "$WORK/sio_run.log" || fail "expected LEAK_NSQ=0"
grep -Fq "REV_DIFF=0" "$WORK/sio_run.log" || fail "expected REV_DIFF=0"

echo "=== 2. Independent C++23 twin corroboration ==="
if command -v g++ >/dev/null 2>&1; then
  g++ -O3 -std=c++23 "$TWIN_SRC" -o "$WORK/pathion_twin"
  "$WORK/pathion_twin" >"$WORK/twin_run.log"
  cat "$WORK/twin_run.log"
  grep -E '^(CENSUS|FWD_WORDS|LEAK_NSQ|REV_DIFF)' "$WORK/sio_run.log" >"$WORK/sio_parity.txt"
  grep -E '^(CENSUS|FWD_WORDS|LEAK_NSQ|REV_DIFF)' "$WORK/twin_run.log" >"$WORK/twin_parity.txt"
  if diff -u "$WORK/sio_parity.txt" "$WORK/twin_parity.txt"; then
    echo "[pathion-32d-gate] PASS 100% bit-exact Sounio <-> C++23 twin parity"
  else
    echo "[pathion-32d-gate] sounio_foreign_diff detected" >&2
    if [ "${SOUNIO_FOREIGN_ORACLE_HARD:-0}" = "1" ]; then
      fail "Sounio <-> C++23 twin mismatch"
    fi
  fi
else
  echo "[pathion-32d-gate] INFO g++ unavailable; skipped C++23 corroboration"
fi

echo "PATHION_32D_ANNIHILATOR_GATE_PASS"
