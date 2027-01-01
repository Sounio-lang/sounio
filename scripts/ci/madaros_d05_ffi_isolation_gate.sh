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
cat >"$WORK/words.sio" <<'SIO'
var roundtrip: f64 = ((1.75 as i64) as f64)
pub fn truncated() -> f64 with Mut { roundtrip }
var before: i64 = 11
var converted: f64 = ((4.5 > 2.0) as i64) as f64
pub fn conversion() -> f64 with Mut { converted }
fn at(a: &[i64; 3], i: i64) -> i64 with Panic { a[i] }
var store: [i64; 3] = [3, 7, 13]
var repeat: [i64; 3] = [5; 3]
var singleton: [i64; 1] = [29]
var after: i64 = 19
var initial: i64 = (4.5 > 2.0) as i64
pub fn borrowed(i: i64) -> i64 with Mut, Panic { at(store, i) }
pub fn get(i: i64) -> i64 with Mut, Panic { store[i] }
pub fn single(i: i64) -> i64 with Mut, Panic { singleton[i] }
pub fn put(i: i64, v: i64) -> i64 with Mut, Panic {
    store[i] = v
    before + after + store[i] + repeat[2] + initial
}
SIO
cat >"$WORK/escape.sio" <<'SIO'
pub fn escape(x: i64) -> Box<i64> with Alloc, Mut { Box::new(x) }
SIO
cat >"$WORK/copy.c" <<'C'
#include <stdint.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
extern long get(long), put(long, long), escape(long), borrowed(long), single(long);
extern double conversion(void), truncated(void);
static int trapped(int mode, long i) {
    pid_t pid = fork();
    if (pid < 0) return 0;
    if (pid == 0) {
        if (mode == 0) get(i);
        else if (mode == 1) put(i, 20);
        else if (mode == 2) borrowed(i);
        else if (mode == 3) single(i);
        else _exit(1);
        _exit(1);
    }
    int s;
    return waitpid(pid,&s,0) == pid && WIFSIGNALED(s) && WTERMSIG(s) == SIGILL;
}
int main(void) {
    if (truncated() != 1.0) return 12;
    if (conversion() != 1.0) return 4;
    if (borrowed(1) != 7) return 5;
    if (single(0) != 29) return 16;
    for (int mode = 0; mode < 3; ++mode)
        if (!trapped(mode,-1) || !trapped(mode,3)) return 6 + mode;
    if (!trapped(3,-1) || !trapped(3,1)) return 17;
    if (get(0) != 3 || get(1) != 7 || get(2) != 13) return 1;
    if (put(1,42) != 78 || get(1) != 42 || get(2) != 13) return 2;
    if (escape(-52) != -52 || escape(INT64_MAX) != INT64_MAX) return 3;
    return 0;
}
C
for ext in obj so; do
  "$RAW" "--emit-$ext" "$WORK/words.sio" -o "$WORK/words.$ext"
  "$RAW" "--emit-$ext" "$WORK/escape.sio" --copy-box-i64 -o "$WORK/copy.$ext"
  "$cc" -O2 -Wl,-z,noexecstack "$WORK/copy.c" "$WORK/words.$ext" "$WORK/copy.$ext" -o "$WORK/copy"
  timeout 15 "$WORK/copy"
  echo "HOSTED_WORDS_PASS format=$ext"
done

# Hosted C entry points intentionally refuse raw pointer parameters. There is
# no declared extent or object-header contract to make `p[i]` bounds-safe.
cat >"$WORK/raw_pointer.sio" <<'SIO'
pub fn raw(p: *mut i64) -> i64 { *p }
SIO
for ext in obj so; do
  rc=0
  timeout 60 "$RAW" "--emit-$ext" "$WORK/raw_pointer.sio" -o "$WORK/raw_pointer.$ext" >"$WORK/raw_pointer.reject" 2>&1 || rc=$?
  if ! sounio_expect_refusal "$rc" "$WORK/raw_pointer.reject" "$WORK/raw_pointer.$ext"; then
    cat "$WORK/raw_pointer.reject" >&2
    fail "raw pointer export was not refused for $ext"
  fi
done
echo "HOSTED_RAW_POINTER_REFUSAL_PASS"

cat >"$WORK/aggregate.sio" <<'SIO'
var store: [i64; 1025] = [0; 1025]
pub fn first() -> i64 with Mut, Panic { store[0] }
SIO
cat >"$WORK/deferred.sio" <<'SIO'
var counter: i64 = 3 ** 2
pub fn initial() -> i64 with Mut { counter }
SIO
cat >"$WORK/wrong_box.sio" <<'SIO'
pub fn escape(x: f64) -> Box<f64> with Alloc, Mut { Box::new(x) }
SIO
for kind in aggregate escape deferred wrong_box; do
  target=()
  reason="error: hosted ELF cannot"
  if [[ $kind == deferred ]]; then reason="error: hosted ELF cannot run deferred global initializers"; fi
  if [[ $kind == wrong_box ]]; then
    target=(--copy-box-i64)
    reason="error: unsupported hosted ELF export signature"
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
for ext in obj so; do
  "$RAW" "--emit-$ext" tests/fixtures/hosted/checked.sio --target aarch64-linux -o "$WORK/checked.$ext"
  readelf -Ws "$WORK/checked.$ext" >"$WORK/symbols"
  for name in quotient checked times diff ninth mixed; do
    grep -Eq "FUNC +GLOBAL .* $name$" "$WORK/symbols"
  done
done
"$RAW" --emit-obj tests/fixtures/hosted/abi.sio --target aarch64-macos -o "$WORK/darwin.o"
[[ $(od -An -tx1 -N8 "$WORK/darwin.o" | tr -d ' \n') == cffaedfe0c000001 ]] || fail "wrong Mach-O architecture"
# A standalone seed and SMDC dependency must never replace hosted lowering.
mkdir -p "$WORK/cache"
cat >"$WORK/value.sio" <<'SIO'
module value
pub fn step(x: i32) -> i32 { x + 1 }
SIO
cat >"$WORK/main.sio" <<'SIO'
use value::{step}
pub fn inc(x:i32) -> i32 { step(x) }
fn main() -> i32 { inc(-1) }
SIO
(
unset SOUNIO_MODULE_IR_CACHE_DIR SOUNIO_MODULE_IR_CACHE_READONLY
"$RAW" --emit-obj "$WORK/main.sio" --target aarch64-linux -o "$WORK/reference.o"
export SOUNIO_MODULE_IR_CACHE_DIR="$WORK/cache"
"$RAW" --native-v2-compile "$WORK/main.sio" -o "$WORK/standalone"
compgen -G "$WORK/cache/*.smdc" >/dev/null || fail "standalone module cache missing"
compgen -G "$WORK/cache/*.smdc_seed" >/dev/null || fail "standalone seed cache missing"
for run in cold warm;do
 "$RAW" --emit-obj "$WORK/main.sio" --target aarch64-linux -o "$WORK/$run.o"
done
cmp "$WORK/reference.o" "$WORK/cold.o"
cmp "$WORK/cold.o" "$WORK/warm.o"
)
echo "MADAROS_D05_FFI_ISOLATION_GATE_OK"
