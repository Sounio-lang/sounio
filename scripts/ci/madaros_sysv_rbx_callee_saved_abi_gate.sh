#!/usr/bin/env bash
# Regression gate: verify Madaros native_v2_compile preserves System V AMD64
# callee-saved rbx (plus rbp, rsp, r12..r15) and 9-arg stack passing on x86_64.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MADAROS="${MADAROS_RAW_BIN:-$ROOT_DIR/bin/madaros-linux-x86_64}"
if [[ ! -x "$MADAROS" ]]; then
  echo "error: Madaros binary not executable: $MADAROS" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-rbx-abi-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SRC="$ROOT_DIR/tests/compiler/sysv_rbx_callee_saved_abi.sio"
ELF="$WORK/sysv_rbx_callee_saved_abi.elf"
CANARY="${CANARY_BIN:-$WORK/sysv_rbx_abi_canary}"

echo "[rbx-abi-gate] madaros=$MADAROS"
"$MADAROS" compile "$SRC" -o "$ELF" >"$WORK/compile.log" 2>&1 || {
  cat "$WORK/compile.log" >&2
  exit 1
}
chmod +x "$ELF"
"$ELF"

if [[ -z "${CANARY_BIN:-}" ]]; then
  g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -pedantic-errors -Werror -fPIE -pie \
    "$ROOT_DIR/scripts/ci/sysv_rbx_abi_canary.cpp" -o "$CANARY"
fi

"$CANARY" "$ELF"
echo "[rbx-abi-gate] PASS"
