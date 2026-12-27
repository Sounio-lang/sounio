#!/usr/bin/env bash
# ADR-028 D-05: explicit FFI resolves in the declared library.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT/stdlib}"
RAW="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}"
[[ -n "$RAW" && -x "$RAW" ]] || { echo "set MADAROS_RAW_BIN to a Madaros ELF" >&2; exit 2; }
ulimit -s unlimited
WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-d05.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

fail() { printf 'madaros_d05_ffi_isolation_gate: FAIL %s\n' "$*" >&2; exit 1; }
cat >"$WORK/a.c" <<'C'
#include <stdint.h>
int64_t d05_anchor(void) { return 1; }
int64_t d05_shared(int64_t n) { return n + 10; }
C
cat >"$WORK/b.c" <<'C'
#include <stdint.h>
int64_t d05_shared(int64_t n) { return n + 20; }
C
cat >"$WORK/transitive.c" <<'C'
#include <stdint.h>
extern int64_t d05_anchor(void);
int64_t d05_dependency_anchor(void) { return d05_anchor(); }
C
gcc -shared -fPIC -Wl,-soname,libd05_a.so "$WORK/a.c" -o "$WORK/libd05_a.so"
gcc -shared -fPIC -Wl,-soname,libd05_b.so "$WORK/b.c" -o "$WORK/libd05_b.so"
gcc -shared -fPIC -Wl,-soname,libd05_transitive.so "$WORK/transitive.c" -L"$WORK" -ld05_a -o "$WORK/libd05_transitive.so"
dependency="$(readelf -d "$WORK/libd05_transitive.so")"
grep -Fq 'Shared library: [libd05_a.so]' <<<"$dependency" ||
  fail "transitive library must depend on the provider of d05_shared"
export LD_LIBRARY_PATH="$WORK${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cat >"$WORK/collision_ffi.sio" <<'SIO'
pub extern "C" from "libd05_a.so" {
    fn d05_anchor() -> i64
}
pub extern "C" from "libd05_b.so" {
    fn d05_shared(n: i64) -> i64
}
SIO
cat >"$WORK/collision.sio" <<'SIO'
use collision_ffi::{d05_anchor, d05_shared}

fn main() -> i64 with IO {
    if d05_anchor() != 1 { return 1 }
    println(d05_shared(2))
    0
}
SIO
cat >"$WORK/transitive_ffi.sio" <<'SIO'
pub extern "C" from "libd05_transitive.so" {
    fn d05_shared(n: i64) -> i64
}
SIO
cat >"$WORK/transitive.sio" <<'SIO'
use transitive_ffi::d05_shared

fn main() -> i64 with IO {
    println(d05_shared(2))
    0
}
SIO

build() {
  local mode="$1" fixture="$2"
  if ! timeout 60 "$RAW" "$mode" "$WORK/$fixture.sio" -o "$WORK/$fixture.elf" >"$WORK/build.log" 2>&1; then
    cat "$WORK/build.log" >&2
    fail "$mode $fixture"
  fi
  chmod +x "$WORK/$fixture.elf"
}

for mode in --native-v2-compile --native-compile; do
  build "$mode" collision
  mapfile -t needed < <(readelf -d "$WORK/collision.elf" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')
  [[ "${needed[0]:-}" == libd05_a.so && "${needed[*]}" == *libd05_b.so* ]] ||
    fail "expected libd05_a.so first, followed by libd05_b.so (got ${needed[*]})"
  got="$(timeout 10 "$WORK/collision.elf")" || fail "run collision"
  [[ "$got" == 22 ]] || fail "expected declared library libd05_b.so to return 22, got $got"
  echo "D05_COLLISION_PASS mode=$mode needed=${needed[*]} result=$got"

  build "$mode" transitive
  rc=0
  timeout 10 "$WORK/transitive.elf" >"$WORK/out" 2>"$WORK/err" || rc=$?
  [[ "$rc" == 126 && ! -s "$WORK/out" ]] ||
    fail "dependency symbol must be refused before the call, got rc=$rc stdout=$(cat "$WORK/out")"
  grep -Fq 'declared FFI symbol not provided by its library' "$WORK/err" || fail "missing isolation diagnostic"
  echo "D05_TRANSITIVE_REFUSAL_PASS mode=$mode exit=$rc"
done
echo "MADAROS_D05_FFI_ISOLATION_GATE_OK"
