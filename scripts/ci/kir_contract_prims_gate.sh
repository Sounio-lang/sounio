#!/usr/bin/env bash
# S2 contract-primitives reader gate.
# The new primitives are checked by all three readers and deliberately have no
# GPU lowering in this stage.  The same exp.kir is therefore a positive check
# and a negative lowering test.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOUC="${SOUC:-$ROOT/bin/souc}"
K="$ROOT/self-hosted/gpu/kir"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

compile() {
  local src="$1" out="$2"
  SOUNIO_SOUC_ENGINE=madaros "$SOUC" compile "$src" -o "$out" >"$W/$(basename "$out").log" 2>&1
  chmod +x "$out"
}

compile "$K/kir0_gfx1201.sio" "$W/gfx"
compile "$K/kir0_ptx.sio" "$W/ptx"
compile "$K/kir0_sass.sio" "$W/sass"

for reader in gfx ptx; do
  "$W/$reader" --check "$K/exp.kir" >"$W/$reader.check"
  grep -qx 'kir0: check PASS' "$W/$reader.check"
done
"$W/sass" --check "$K/exp.kir" >"$W/sass.check"
grep -qx 'kir0: check PASS' "$W/sass.check"

for reader in gfx ptx; do
  if "$W/$reader" "$K/exp.kir" >"$W/$reader.lower" 2>&1; then
    echo "FAIL: $reader silently lowered an S2 contract primitive" >&2
    exit 1
  fi
  grep -q '^kir0: lowering refused: contract primitive `' "$W/$reader.lower"
done
if "$W/sass" "$K/exp.kir" 89 >"$W/sass.lower" 2>&1; then
  echo "FAIL: sass silently lowered an S2 contract primitive" >&2
  exit 1
fi
grep -q '^kir0: lowering refused: contract primitive `' "$W/sass.lower"

echo "PASS: exp.kir checks in gfx1201/PTX/SASS readers; all three refuse S2 lowering"
