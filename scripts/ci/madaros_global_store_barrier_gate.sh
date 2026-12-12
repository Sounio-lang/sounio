#!/usr/bin/env bash
# Type-directed global-store barrier gate. A scalar value that happens to be
# in the handle-id range must not pin loop-region allocations; a real handle in
# a global must still be retained and readable.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="[madaros-global-store-barrier]"
fail() { echo "$TAG FAIL: $*" >&2; exit 1; }

RAW="${MADAROS_RAW_BIN:-}"
[[ -n "$RAW" && -x "$RAW" ]] || fail "set MADAROS_RAW_BIN to a source-built Madaros ELF"
[[ "$(head -c 2 "$RAW")" != '#!' ]] || fail "MADAROS_RAW_BIN is a wrapper, not a raw ELF"

WORK="$(mktemp -d /tmp/sounio-madaros-global-store-barrier.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

build_and_run() {
  local src="$1" label="$2"
  local elf="$WORK/$label.elf" out="$WORK/$label.out" rc=0
  MADAROS_RAW_BIN="$RAW" "$ROOT_DIR/bin/madaros" build "$src" -o "$elf" >"$WORK/$label.build.log" 2>&1 \
    || { tail -n 30 "$WORK/$label.build.log" >&2; fail "$label: compile failed"; }
  timeout 300 "$elf" >"$out" 2>&1 || rc=$?
  [[ "$rc" == 0 ]] || { cat "$out" >&2; fail "$label: runtime exited $rc"; }
  grep -qxF "$(sed -n 's|^//@ expect-stdout: *||p' "$src" | head -1)" "$out" \
    || fail "$label: expected marker missing"
  echo "$TAG PASS: $label"
}

RP="$ROOT_DIR/tests/run-pass"
build_and_run "$RP/madaros_global_i64_store_barrier_positive.sio" positive_i64
build_and_run "$RP/madaros_global_i64_store_barrier_negated.sio" negated_i64
build_and_run "$RP/madaros_global_real_handle_store_barrier.sio" real_handle
build_and_run "$RP/slh_dsa_sha2_128s_c2.sio" slh_dsa_sha2_128s_c2
echo "$TAG PASS: scalar global stores are type-directed and real handles remain tracked"
