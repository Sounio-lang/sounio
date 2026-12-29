#!/usr/bin/env bash
# Regression gate (ADR-133):
#   1. Exact 1280-bit Payne-Hanek 2/pi range reduction for tan(x) on |x| >= 2^50
#      up to DBL_MAX (closes KL-22), verified against libquadmath tanq across
#      50,000+ huge inputs including Kahan's 6381956970095103 * 2^797 (0 ULP;
#      overall max <= 3 integer ULP from the existing sinr/cosr tail).
#   2. System V AMD64 callee-saved rbx (plus r12..r15, rbp, rsp) preservation
#      across ALL native math builtin emitters (tan, atan, atan2, asin, acos,
#      tanh, pow, tgamma, sin, cos, exp, log, sqrt, floor, ceil).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MADAROS="${MADAROS_RAW_BIN:-$ROOT_DIR/bin/madaros-linux-x86_64}"
if [[ ! -x "$MADAROS" ]]; then
  echo "error: Madaros binary not executable: $MADAROS" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-kl22-rbx-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SRC="$ROOT_DIR/tests/run-pass/kl22_tan_payne_hanek_huge.sio"
ELF="$WORK/kl22_tan_payne_hanek_huge.elf"
ORACLE="${ORACLE_BIN:-$WORK/kl22_payne_hanek_and_math_rbx_oracle}"

echo "[kl22-rbx-gate] madaros=$MADAROS"
# emit_builtin_ffi_pow / emit_builtin_ffi_tgamma recurse with NativeCompiler by
# value and need >8 MiB compiler stack on x86_64.
ulimit -s 65536 2>/dev/null || ulimit -s unlimited 2>/dev/null || true
"$MADAROS" compile "$SRC" -o "$ELF" >"$WORK/compile.log" 2>&1 || {
  cat "$WORK/compile.log" >&2
  exit 1
}
chmod +x "$ELF"
"$ELF"

if [[ -z "${ORACLE_BIN:-}" ]]; then
  g++-14 -std=gnu++23 -O2 -Wall -Wextra -Werror -fPIE -pie \
    "$ROOT_DIR/scripts/ci/kl22_payne_hanek_and_math_rbx_oracle.cpp" \
    -lquadmath -o "$ORACLE"
fi

"$ORACLE" "$ELF"
echo "[kl22-rbx-gate] PASS"
