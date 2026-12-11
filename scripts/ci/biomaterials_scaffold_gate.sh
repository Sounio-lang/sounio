#!/usr/bin/env bash
# CI gate for stdlib/biomaterials (hydrolytic degradation, percolation mechanics, epistemic refusal, C++23 twin parity).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "== Biomaterials Scaffold Degradation, Percolation Mechanics & Epistemic Refusal Gate =="

for mod in \
  stdlib/biomaterials/hydrolytic_degradation.sio \
  stdlib/biomaterials/scaffold_mechanics.sio \
  stdlib/biomaterials/epistemic_safety.sio \
  stdlib/biomaterials/drug_release_pbpk.sio \
  stdlib/biomaterials/mod.sio \
  tests/stdlib/biomaterials/test_biomaterials_scaffold_e2e.sio \
  tests/stdlib/biomaterials/refusal_strict_acidosis_witness.sio \
  tests/stdlib/biomaterials/refusal_strict_late_dump_witness.sio
do
  echo "[bio-gate] >>> check $mod"
  "$SOUC_BIN" check "$mod" >"$TMP_DIR/check.log" 2>&1 || { cat "$TMP_DIR/check.log" >&2; exit 1; }
done

echo "[bio-gate] >>> run test_biomaterials_scaffold_e2e.sio"
"$SOUC_BIN" run "tests/stdlib/biomaterials/test_biomaterials_scaffold_e2e.sio" >"$TMP_DIR/e2e.out" 2>&1 || {
  cat "$TMP_DIR/e2e.out" >&2
  exit 1
}
grep -q "BIOMATERIALS_SCAFFOLD_E2E_OK" "$TMP_DIR/e2e.out" || {
  cat "$TMP_DIR/e2e.out" >&2
  echo "[bio-gate] FAIL: missing BIOMATERIALS_SCAFFOLD_E2E_OK" >&2
  exit 1
}
echo "[bio-gate] <<< test_biomaterials_scaffold_e2e PASS"

echo "[bio-gate] >>> negative strict refusal witness (refusal_strict_acidosis_witness.sio)"
set +e
"$SOUC_BIN" run "tests/stdlib/biomaterials/refusal_strict_acidosis_witness.sio" >"$TMP_DIR/refusal.out" 2>&1
rc_ref=$?
set -e
if [[ $rc_ref -eq 0 ]]; then
  cat "$TMP_DIR/refusal.out" >&2
  echo "[bio-gate] FAIL: refusal_strict_acidosis_witness exited 0!" >&2
  exit 1
fi
echo "[bio-gate] <<< refusal_strict_acidosis_witness exited $rc_ref (expected != 0) PASS"

echo "[bio-gate] >>> negative strict refusal witness (refusal_strict_late_dump_witness.sio)"
set +e
"$SOUC_BIN" run "tests/stdlib/biomaterials/refusal_strict_late_dump_witness.sio" >"$TMP_DIR/refusal_late.out" 2>&1
rc_late=$?
set -e
if [[ $rc_late -eq 0 ]]; then
  cat "$TMP_DIR/refusal_late.out" >&2
  echo "[bio-gate] FAIL: refusal_strict_late_dump_witness exited 0!" >&2
  exit 1
fi
echo "[bio-gate] <<< refusal_strict_late_dump_witness exited $rc_late (expected != 0) PASS"

TWIN_BIN=""
if command -v g++ >/dev/null 2>&1; then
  g++ -std=c++23 -O2 -Wall -Wextra -Werror \
    tests/stdlib/biomaterials/twins/biomaterials_scaffold_twin.cpp \
    -o "$TMP_DIR/biomaterials_scaffold_twin"
  TWIN_BIN="$TMP_DIR/biomaterials_scaffold_twin"
elif [[ -n "${BIOMATERIALS_TWIN_BIN:-}" && -x "${BIOMATERIALS_TWIN_BIN}" ]]; then
  TWIN_BIN="$BIOMATERIALS_TWIN_BIN"
fi

if [[ -n "$TWIN_BIN" ]]; then
  echo "[bio-gate] >>> run C++23 twin parity check"
  "$TWIN_BIN" "$TMP_DIR/e2e.out" >"$TMP_DIR/twin.out" 2>&1 || {
    cat "$TMP_DIR/twin.out" >&2
    exit 1
  }
  grep -q "BIOMATERIALS_CPP23_TWIN_PARITY_PASS" "$TMP_DIR/twin.out" || {
    cat "$TMP_DIR/twin.out" >&2
    exit 1
  }
  cat "$TMP_DIR/twin.out"
fi

echo "BIOMATERIALS_SCAFFOLD_GATE_PASS"
