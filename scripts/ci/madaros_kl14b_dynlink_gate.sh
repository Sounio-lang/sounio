#!/usr/bin/env bash
# KL-14b: Madaros must emit a dynamically linked ELF that resolves one
# non-builtin extern (kl14b_add) from a controlled shared library.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source scripts/lib/classify_compile.sh

SRC=tests/run-pass/kl14b_dynlink_one_symbol.sio
PROBE_C=tests/fixtures/kl14b/kl14b_probe.c
WORKDIR="${TMPDIR:-/tmp}/sounio-kl14b-$$"
mkdir -p "$WORKDIR"
trap 'rm -rf "$WORKDIR"' EXIT

SO="$WORKDIR/libkl14b_probe.so"
OUT="$WORKDIR/kl14b_dynlink_one_symbol.elf"

SOUC="${SOUC:-$ROOT/bin/souc}"
RAW="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-${MADAROS_BIN:-}}}"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT/stdlib}"
[[ -x "$SOUC" ]] || { echo "madaros_kl14b_dynlink_gate: souc not executable: $SOUC" >&2; exit 2; }
[[ -n "$RAW" && -x "$RAW" ]] || {
  echo "madaros_kl14b_dynlink_gate: set MADAROS_RAW_BIN to a Madaros ELF" >&2
  exit 2
}

gcc -shared -fPIC -O0 -o "$SO" "$PROBE_C"

if ! MADAROS_RAW_BIN="$RAW" "$SOUC" build "$SRC" -o "$OUT" >"$WORKDIR/compile.out" 2>"$WORKDIR/compile.err"; then
  echo "madaros_kl14b_dynlink_gate: FAIL compile" >&2
  cat "$WORKDIR/compile.out" "$WORKDIR/compile.err" >&2
  exit 1
fi

if ! command -v readelf >/dev/null 2>&1; then
  echo "madaros_kl14b_dynlink_gate: readelf missing" >&2
  exit 2
fi

dyn="$(readelf -d "$OUT" 2>/dev/null || true)"
echo "$dyn" | grep -q 'Shared library: \[libkl14b_probe.so\]' || {
  echo "madaros_kl14b_dynlink_gate: FAIL missing DT_NEEDED libkl14b_probe.so" >&2
  echo "$dyn" >&2
  readelf -l "$OUT" >&2 || true
  exit 1
}
readelf -l "$OUT" | grep -q 'INTERP' || {
  echo "madaros_kl14b_dynlink_gate: FAIL missing PT_INTERP" >&2
  exit 1
}
readelf -l "$OUT" | grep -q 'DYNAMIC' || {
  echo "madaros_kl14b_dynlink_gate: FAIL missing PT_DYNAMIC" >&2
  exit 1
}

chmod +x "$OUT"
export LD_LIBRARY_PATH="$WORKDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
set +e
got="$("$OUT" 2>"$WORKDIR/run.err")"
rc=$?
set -e
if [[ $rc -ne 0 ]] || ! echo "$got" | grep -q 'kl14b_dynlink_one_symbol: PASS'; then
  echo "madaros_kl14b_dynlink_gate: FAIL run rc=$rc stdout=[$got]" >&2
  echo "--- stderr ---" >&2
  cat "$WORKDIR/run.err" >&2 || true
  echo "--- readelf -d ---" >&2
  readelf -d "$OUT" >&2 || true
  echo "--- readelf -l ---" >&2
  readelf -l "$OUT" >&2 || true
  exit 1
fi

# An explicit form of the legacy probe must retain its working binding.
known_src="$WORKDIR/known_library.sio"
known_out="$WORKDIR/known_library.elf"
sed 's/^extern "C" {/extern "C" from "libkl14b_probe.so" {/' "$SRC" >"$known_src"
MADAROS_RAW_BIN="$RAW" "$SOUC" build "$known_src" -o "$known_out"
known_dyn="$(readelf -d "$known_out")"
grep -Fq 'Shared library: [libkl14b_probe.so]' <<<"$known_dyn"
chmod +x "$known_out"
[[ "$("$known_out")" == "$got" ]]

expect_refusal() {
  local src="$1" pattern="$2" mode="${3:-build}"
  local out="$src.elf" log="$src.log"
  local -a compiler=("$RAW" "$mode")
  if [[ "$mode" == build ]]; then compiler=("$SOUC" build); fi
  local rc=0
  MADAROS_RAW_BIN="$RAW" "${compiler[@]}" "$src" -o "$out" >"$log" 2>&1 || rc=$?
  if [[ -e "$out" ]] || ! sounio_expect_refusal "$rc" "$log" "$out" "$pattern"; then
    echo "madaros_kl14b_dynlink_gate: FAIL expected [$pattern] and no ELF" >&2
    cat "$log" >&2
    exit 1
  fi
}

cat >"$WORKDIR/custom.c" <<'C'
#include <stdint.h>
int64_t d04_inc(int64_t value) { return value + 1; }
double d04_mix(double a, double b) { return 2.0 * a + b; }
uint64_t d04_pack(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f)
{
    return a * 100000 + b * 10000 + c * 1000 + d * 100 + e * 10 + f;
}
C
gcc -shared -fPIC -O0 -Wl,-soname,libd04_custom.so -o "$WORKDIR/libd04_custom.so" "$WORKDIR/custom.c"

cat >"$WORKDIR/custom.sio" <<'SIO'
pub extern "C" from "libd04_custom.so" {
    fn d04_inc(x: i64) -> i64
    fn d04_mix(a: f64, b: f64) -> f64
    fn d04_pack(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64
}
SIO
cat >"$WORKDIR/declared.sio" <<'SIO'
use custom::{d04_inc, d04_mix, d04_pack}

extern "C" from "libm.so.6" {
    fn cbrt(x: f64) -> f64
}

fn main() -> i32 with IO {
    let value = cbrt(27.0)
    if !(value >= 2.999999999999 && value <= 3.000000000001) { return 1 }
    if d04_inc(41) != 42 { return 2 }
    if d04_mix(4.0, 3.0) != 11.0 { return 3 }
    if d04_pack(1 as u64, 2 as u64, 3 as u64, 4 as u64, 5 as u64, 6 as u64) != (123456 as u64) { return 4 }
    println("D04_DECLARED_LIBRARIES_OK")
    0
}
SIO
MADAROS_RAW_BIN="$RAW" "$SOUC" build "$WORKDIR/declared.sio" -o "$WORKDIR/declared.elf"
declared_dyn="$(readelf -d "$WORKDIR/declared.elf")"
grep -Fq 'Shared library: [libm.so.6]' <<<"$declared_dyn"
grep -Fq 'Shared library: [libd04_custom.so]' <<<"$declared_dyn"
chmod +x "$WORKDIR/declared.elf"
[[ "$("$WORKDIR/declared.elf")" == D04_DECLARED_LIBRARIES_OK ]]

cat >"$WORKDIR/unsupported.sio" <<'SIO'
extern "C" from "libd04_custom.so" {
    fn unsupported(x: i32) -> i32
}
fn main() {}
SIO
expect_refusal "$WORKDIR/unsupported.sio" 'unsupported ABI in declared FFI binding unsupported'

for args in 'x: i64, y: f64' 'x: f64, y: f64, z: f64' \
    'a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64'; do
  printf 'extern "C" from "libd04_custom.so" { fn bad(%s) -> i64 }\nfn main() {}\n' "$args" >"$WORKDIR/bad.sio"
  expect_refusal "$WORKDIR/bad.sio" 'unsupported ABI in declared FFI binding bad'
done

cat >"$WORKDIR/declared_ffi.sio" <<'SIO'
extern "C" from "libm.so.6" { fn cbrt(x: f64) -> f64 }
fn main() -> i32 with IO {
    if cbrt(8.0) < 1.99 { return 1 }
    0
}
SIO
for mode in --ir-dump --ir-roundtrip; do
  "$RAW" "$mode" "$WORKDIR/declared_ffi.sio" >"$WORKDIR/soir.log" 2>&1 || { cat "$WORKDIR/soir.log" >&2; exit 1; }
  grep -Eq "^${mode#--}: (OK )?bytes=[1-9]" "$WORKDIR/soir.log"
done
# The object carries the loader relocations and SONAMEs. Link it with
# a stock toolchain and execute all four signatures from the source above.
"$RAW" --emit-obj "$WORKDIR/declared.sio" -o "$WORKDIR/declared.o"
readelf -Wr "$WORKDIR/declared.o" >"$WORKDIR/relocs"
for loader in dlopen dlinfo dlsym dladdr1 dlclose; do
  grep -Eq "R_X86_64_GOTPCREL[[:space:]].* $loader - 4$" "$WORKDIR/relocs"
done
gcc -Wl,-z,noexecstack "$WORKDIR/declared.o" -Wl,--no-as-needed -L"$WORKDIR" -ld04_custom -lm -ldl -o "$WORKDIR/from-object"
object_output=$("$WORKDIR/from-object")
[[ $object_output == D04_DECLARED_LIBRARIES_OK ]]


cat >"$WORKDIR/conflicting.sio" <<'SIO'
extern "C" from "libd04_a.so" { fn d04_inc(x: i64) -> i64 }
extern "C" from "libd04_b.so" { fn d04_inc(x: i64) -> i64 }
fn main() {}
SIO
expect_refusal "$WORKDIR/conflicting.sio" 'conflicting declared FFI binding d04_inc'

cat >"$WORKDIR/collision.sio" <<'SIO'
extern "C" from "libd04_custom.so" { fn sqrt(x: f64) -> f64 }
fn main() {}
SIO
expect_refusal "$WORKDIR/collision.sio" 'conflicting declared FFI binding sqrt'

# Legacy symbols have a registered provider. Do not silently substitute it.
for soname in libd04_unknown.so libm.so.6 libzstd.so.1; do
  sed "s/libkl14b_probe.so/$soname/" "$known_src" >"$WORKDIR/wrong.sio"
  expect_refusal "$WORKDIR/wrong.sio" 'conflicting declared FFI binding kl14b_add'
done

# These native entry points separately parse dependencies.
cat >"$WORKDIR/dep.sio" <<'SIO'
extern "C" from "path/libd04_invalid.so" {
    fn kl14b_add(a: i64, b: i64) -> i64
}
pub fn sum() -> i64 { kl14b_add(40, 2) }
SIO
cat >"$WORKDIR/imported.sio" <<'SIO'
use dep::{sum}
fn main() with IO, Mut, Panic, Div { print_int(sum()) }
SIO
for mode in --native-compile --native-v2-compile; do
  expect_refusal "$WORKDIR/imported.sio" 'invalid FFI library soname "path/libd04_invalid.so"' "$mode"
done

sed -i 's@path/libd04_invalid.so@libm.so.6@' "$WORKDIR/dep.sio"
for mode in --native-compile --native-v2-compile; do
  expect_refusal "$WORKDIR/imported.sio" 'conflicting declared FFI binding kl14b_add' "$mode"
done

echo "MADAROS_KL14B_DYNLINK_GATE_OK"
