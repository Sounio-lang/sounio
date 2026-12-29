#!/usr/bin/env bash
# Native ARM64 (AAPCS64) interprocedural callee-saved ABI & >8-arg stack/indirect gate.
# Run on an AArch64 host (e.g. ARM Cortex-X925 spark-3c59) with a pre-cross-compiled
# ELF passed via A64_ELF, or cross-compile on x86_64 via MADAROS_RAW_BIN.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-aapcs64-abi-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SRC="$ROOT_DIR/tests/compiler/aapcs64_interproc_callee_saved_abi.sio"
ELF="${A64_ELF:-$WORK/aapcs64_interproc_callee_saved_abi.elf}"
CANARY="${A64_CANARY_BIN:-$WORK/aapcs64_interproc_abi_canary}"

if [[ -z "${A64_ELF:-}" ]]; then
  MADAROS="${MADAROS_RAW_BIN:-$ROOT_DIR/bin/madaros}"
  export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
  echo "[aapcs64-abi-gate] cross-compiling $SRC with $MADAROS"
  "$MADAROS" compile "$SRC" -o "$ELF" --target aarch64-linux >"$WORK/compile.log" 2>&1 || {
    cat "$WORK/compile.log" >&2
    exit 1
  }
fi

chmod +x "$ELF"
echo "[aapcs64-abi-gate] running ELF $ELF"
"$ELF"
echo "[aapcs64-abi-gate] ELF exit=0"

if [[ -z "${A64_CANARY_BIN:-}" ]]; then
  CXX="${CXX:-g++}"
  "$CXX" -std=c++23 -O2 -Wall -Wextra -Wpedantic -pedantic-errors -Werror \
    "$ROOT_DIR/scripts/ci/aapcs64_interproc_abi_canary.cpp" -o "$CANARY"
fi

"$CANARY" "$ELF"
echo "MADAROS_AAPCS64_INTERPROC_ABI_GATE_OK"
