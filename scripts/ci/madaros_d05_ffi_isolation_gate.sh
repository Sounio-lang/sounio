#!/usr/bin/env bash
# ADR-028 D-05: explicit FFI resolves in the declared library.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source scripts/lib/classify_compile.sh
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT/stdlib}"
RAW="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}"
[[ -n "$RAW" && -x "$RAW" ]] || { echo "set MADAROS_RAW_BIN to a Madaros ELF" >&2; exit 2; }
ulimit -s 1048576
WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-d05.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

fail() { printf 'madaros_d05_ffi_isolation_gate: FAIL %s\n' "$*" >&2; exit 1; }
case ${SOUNIO_LINUX_LIBC:-glibc} in
  glibc) cc=gcc; loader=/lib64/ld-linux-x86-64.so.2 ;;
  musl) cc=musl-gcc; loader=/lib/ld-musl-x86_64.so.1 ;;
  *) fail "unsupported libc" ;;
esac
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
"$cc" -shared -fPIC -Wl,-soname,libd05_a.so "$WORK/a.c" -o "$WORK/libd05_a.so"
"$cc" -shared -fPIC -Wl,-soname,libd05_b.so "$WORK/b.c" -o "$WORK/libd05_b.so"
"$cc" -shared -fPIC -Wl,-soname,libd05_transitive.so "$WORK/transitive.c" -L"$WORK" -ld05_a -o "$WORK/libd05_transitive.so"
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
  interpreter="$(readelf -lW "$WORK/collision.elf")"
  grep -Fq "Requesting program interpreter: $loader]" <<<"$interpreter" || fail "expected $loader"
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

# Export two distinct addresses and call the second through the C ABI.
# The global scope deliberately contains a competing definition.
cat >"$WORK/export.sio" <<'SIO'
extern "C" from "libd05_b.so" {
    fn d05_shared(n: i64) -> i64
}
pub fn mixed(x: f64, y: i64, z: f64) -> f64 { x + (y as f64) + z }
pub fn baseline(x: i64) -> i64 { x + 1 }
pub fn observed(x: i64) -> i64 with IO { d05_shared(x) }
SIO
cat >"$WORK/client.c" <<'C'
#include <stdint.h>
extern int64_t baseline(int64_t);
extern int64_t observed(int64_t);
int main(void) {
    if (baseline(2) != 3) return 1;
    if (observed(2) != 22) return 2;
    return 0;
}
C
"$RAW" --emit-obj "$WORK/export.sio" -o "$WORK/export.o"
"$cc" -Wl,-z,noexecstack "$WORK/client.c" "$WORK/export.o" -Wl,--no-as-needed -L"$WORK" -ld05_b -ldl -o "$WORK/client-obj"
LD_PRELOAD="$WORK/libd05_a.so" "$WORK/client-obj"
# ET_REL carries no DT_NEEDED. The final link must retain the provider.
"$cc" -Wl,-z,noexecstack "$WORK/client.c" "$WORK/export.o" -ldl -o "$WORK/missing"
rc=0
LD_PRELOAD="$WORK/libd05_a.so" "$WORK/missing" >"$WORK/out" 2>"$WORK/err" || rc=$?
[[ $rc == 126 && ! -s "$WORK/out" ]] || fail "missing provider returned $rc"
grep -Fq 'declared FFI symbol not provided by its library' "$WORK/err" || fail "missing provider diagnostic"
"$RAW" --emit-so "$WORK/export.sio" -o "$WORK/libobserve.so"
readelf -dW "$WORK/libobserve.so" >"$WORK/dynamic"
grep -Fq 'Shared library: [libd05_b.so]' "$WORK/dynamic"
if grep -Fq TEXTREL "$WORK/dynamic"; then fail "dynamic writes to text"; fi
readelf -Wr "$WORK/libobserve.so" >"$WORK/relocations"
grep -Eq 'R_X86_64_GLOB_DAT.* dlsym ' "$WORK/relocations"
"$cc" "$WORK/client.c" -L"$WORK" -lobserve -o "$WORK/client-so"
LD_PRELOAD="$WORK/libd05_a.so" "$WORK/client-so"
# The C caller keeps RBX live across a normal arithmetic function, then
# checks independent SysV integer and SSE argument positions.
cat >"$WORK/abi.c" <<'C'
#include <stdint.h>
extern int64_t baseline(int64_t);
extern double mixed(double, int64_t, double);
int main(void) {
    register int64_t guard __asm__("rbx") = 98765;
    __asm__ volatile ("" : "+r"(guard));
    int64_t y = baseline(2);
    __asm__ volatile ("" : "+r"(guard));
    if (guard != 98765 || y != 3) return 3;
    if (mixed(1.25, 4, 2.5) != 7.75) return 4;
    return 0;
}
C
for artifact in export.o libobserve.so; do
  "$cc" -O2 -Wl,-z,noexecstack "$WORK/abi.c" "$WORK/$artifact" -Wl,--no-as-needed -L"$WORK" -ld05_b -ldl -o "$WORK/abi"
  "$WORK/abi"
done

# Two local thunks for the same declaration, plus an implicit import.
cat >"$WORK/other.sio" <<'SIO'
extern "C" from "libd05_b.so" { fn d05_shared(n: i64) -> i64 }
extern "C" { fn kl14b_add(a: i64, b: i64) -> i64 }
pub fn other(x: i64) -> i64 with IO { kl14b_add(d05_shared(x), 1) }
SIO
cat >"$WORK/pair.c" <<'C'
long kl14b_add(long a, long b) { return a + b; }
extern long other(long);
extern long observed(long);
int main(void) { return other(2) != 23 || observed(2) != 22; }
C
"$RAW" --emit-obj "$WORK/other.sio" -o "$WORK/other.o"
"$cc" -Wl,-z,noexecstack "$WORK/pair.c" "$WORK/export.o" "$WORK/other.o" -Wl,--no-as-needed -L"$WORK" -ld05_b -ldl -o "$WORK/pair"
timeout 10 env LD_PRELOAD="$WORK/libd05_a.so" "$WORK/pair"

cat >"$WORK/global.sio" <<'SIO'
extern "C" from "libd05_b.so" { fn d05_shared(n: i64) -> i64 }
var counter: i64 = 17
pub fn borrowed() -> i64 with Mut { let p = &counter; *p }
pub fn recalled() -> i64 with Mut { counter }
pub fn remember(x: i64) -> i64 with IO, Mut { counter = d05_shared(x); counter }
SIO
cat >"$WORK/heap.sio" <<'SIO'
extern "C" from "libd05_b.so" { fn d05_shared(n: i64) -> i64 }
pub fn boxed(x: i64) -> i64 with IO, Alloc, Mut, Panic {
    let value = Box::new(d05_shared(x))
    *value
}
SIO
cat >"$WORK/spill.sio" <<'SIO'
pub fn seventh(a:i64,b:i64,c:i64,d:i64,e:i64,f:i64,g:i64) -> i64 {
    a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g
}
pub fn spilled(a:f64,b:i64,c:f64,d:i64,e:f64,f:i64,g:f64,h:i64,i:f64,j:i64,k:f64,l:i64,m:i64,n:f64,o:f64,p:f64) -> f64 {
    a + c + e + g + i + k + n + o + p + ((b + d + f + h + j + l + 10*m) as f64)
}
SIO
cat >"$WORK/host.c" <<'C'
#include <pthread.h>
extern long seventh(long,long,long,long,long,long,long);
extern double spilled(double,long,double,long,double,long,double,long,double,long,double,long,long,double,double,double);
extern long borrowed(void), recalled(void), remember(long), boxed(long);
static void *run(void *arg) {
    for (long n = 0; n < 32; ++n)
        if (boxed(n) != n+20) return arg;
    return 0;
}
int main(void) {
    if (seventh(1,2,3,4,5,6,7) != 140) return 11;
    if (spilled(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16.25) != 253.25) return 12;
    if (borrowed() != 17 || recalled() != 17 || remember(7) != 27 || recalled() != 27 || borrowed() != 27) return 13;
    pthread_t t;
    void *res = 0;
    if (pthread_create(&t, 0, run, &t)) return 14;
    if (run(&t) || pthread_join(t, &res) || res) return 15;
    return 0;
}
C
for ext in obj so; do
  artifacts=()
  for kind in spill global heap; do
    out="$WORK/$kind.$ext"
    "$RAW" "--emit-$ext" "$WORK/$kind.sio" -o "$out"
    artifacts+=("$out")
    if [[ $ext == so ]]; then
      readelf -dW "$out" >"$WORK/dynamic"
      if grep -q TEXTREL "$WORK/dynamic"; then fail "text relocation in $kind"; fi
    fi
  done
  "$cc" -pthread -O2 -Wl,-z,noexecstack "$WORK/host.c" "${artifacts[@]}" -Wl,--no-as-needed -L"$WORK" -ld05_b -ldl -o "$WORK/host"
  timeout 15 env LD_PRELOAD="$WORK/libd05_a.so" "$WORK/host"
  echo "D05_HOST_PASS format=$ext"
done
cat >"$WORK/aggregate.sio" <<'SIO'
var store: [i64; 3] = [0; 3]
pub fn first() -> i64 with Mut, Panic { store[0] }
SIO
cat >"$WORK/escape.sio" <<'SIO'
pub fn escape(x: i64) -> Box<i64> with Alloc, Mut { Box::new(x) }
SIO
cat >"$WORK/deferred.sio" <<'SIO'
var counter: i64 = (4.5 > 2.0) as i64
pub fn initial() -> i64 with Mut { counter }
SIO
cat >"$WORK/checked.sio" <<'SIO'
pub fn checked(x: i32, y: i32) -> i32 { x + y }
SIO
for kind in aggregate escape deferred checked; do
  target=()
  reason="error: hosted ELF cannot"
  if [[ $kind == deferred ]]; then reason="error: hosted ELF cannot run deferred global initializers"; fi
  if [[ $kind == checked ]]; then
    target=(--target aarch64-linux)
    reason="error: hosted AArch64 cannot represent checked i32 arithmetic"
  fi
  if [[ $kind == escape ]]; then reason="error: unsupported hosted ELF export signature"; fi
  for ext in obj so; do
    rc=0
    timeout 60 "$RAW" "--emit-$ext" "$WORK/$kind.sio" "${target[@]}" -o "$WORK/$kind.$ext" >"$WORK/reject" 2>&1 || rc=$?
    if ! sounio_expect_refusal "$rc" "$WORK/reject" "$WORK/$kind.$ext" "$reason"; then
      cat "$WORK/reject" >&2
      fail "wrong $kind rejection for $ext"
    fi
    [[ ! -e "$WORK/$kind.$ext" ]] || fail "partial $ext for $kind"
  done
done
# Cross-target artifacts must contain actual AArch64 code and public entries.
for ext in obj so; do
  "$RAW" "--emit-$ext" tests/fixtures/hosted/abi.sio --target aarch64-linux -o "$WORK/arm.$ext"
  readelf -h "$WORK/arm.$ext" >"$WORK/header"
  grep -Eq 'Machine:.*AArch64' "$WORK/header"
  readelf -Ws "$WORK/arm.$ext" >"$WORK/symbols"
  for name in answer blend; do
    grep -Eq "FUNC +GLOBAL .* $name$" "$WORK/symbols"
  done
done
cat >"$WORK/imported_dep_struct_leak.sio" <<'SIO'
use darwin_pbpk::core::pbpk28_params::*

pub fn pbpk28_kp_double() -> f64 {
    let _s = pbpk28_state_zero()
    pbpk28_rapamycin_fullvd_kp_factor() * 2.0
}
SIO
cat >"$WORK/dep_leak_client.c" <<'C'
#include <math.h>
extern double pbpk28_kp_double(void);
int main(void) {
    double v = pbpk28_kp_double();
    return fabs(v - 41.630128) < 1e-6 ? 0 : 1;
}
C
for ext in obj so; do
  dep_out="$WORK/imported_dep_struct_leak.$ext"
  if ! timeout 60 "$RAW" "--emit-$ext" "$WORK/imported_dep_struct_leak.sio" -o "$dep_out" >"$WORK/dep_leak.log" 2>&1; then
    cat "$WORK/dep_leak.log" >&2
    fail "into_acc leaked non-scalar dependency export into --emit-$ext"
  fi
  readelf -Ws "$dep_out" >"$WORK/dep_leak.syms"
  grep -Eq 'FUNC +GLOBAL .* pbpk28_kp_double$' "$WORK/dep_leak.syms" || fail "missing global pbpk28_kp_double in $ext"
  if grep -Eq 'FUNC +GLOBAL .* pbpk28_state_zero$' "$WORK/dep_leak.syms"; then
    fail "dependency pub fn pbpk28_state_zero leaked as GLOBAL export in $ext"
  fi
  "$cc" -Wl,-z,noexecstack "$WORK/dep_leak_client.c" "$dep_out" -o "$WORK/dep_leak_client"
  timeout 10 "$WORK/dep_leak_client" || fail "dep_leak_client failed for $ext"
done
echo "D05_DEP_EXPORT_ISOLATION_PASS"
echo "MADAROS_D05_FFI_ISOLATION_GATE_OK"
