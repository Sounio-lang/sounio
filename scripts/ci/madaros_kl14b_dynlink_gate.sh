#!/usr/bin/env bash
# KL-14b: Madaros must emit a dynamically linked ELF that resolves one
# non-builtin extern (kl14b_add) from a controlled shared library.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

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

# D-04: use the same valid symbol with an unknown library declaration. A
# symbol-only lookup could silently bind it to the test library above.
known_src="$WORKDIR/known_library.sio"
known_out="$WORKDIR/known_library.elf"
sed 's/^extern "C" {/extern "C" from "libkl14b_probe.so" {/' "$SRC" >"$known_src"
MADAROS_RAW_BIN="$RAW" "$SOUC" build "$known_src" -o "$known_out"
known_dyn="$(readelf -d "$known_out")"
grep -Fq 'Shared library: [libkl14b_probe.so]' <<<"$known_dyn"
chmod +x "$known_out"
[[ "$("$known_out")" == "$got" ]]

unknown_src="$WORKDIR/unknown_library.sio"
unknown_out="$WORKDIR/unknown_library.elf"
unknown_log="$WORKDIR/unknown_library.log"
sed 's/^extern "C" {/extern "C" from "libd04_unknown.so" {/' "$SRC" >"$unknown_src"
if MADAROS_RAW_BIN="$RAW" "$SOUC" build "$unknown_src" -o "$unknown_out" >"$unknown_log" 2>&1; then
  echo "madaros_kl14b_dynlink_gate: FAIL accepted an unknown FFI library" >&2
  readelf -d "$unknown_out" >&2 || true
  exit 1
fi
if [[ -e "$unknown_out" ]] || ! grep -Fq 'unknown FFI library "libd04_unknown.so"' "$unknown_log"; then
  echo "madaros_kl14b_dynlink_gate: FAIL expected the unknown-library diagnostic and no ELF" >&2
  cat "$unknown_log" >&2
  exit 1
fi

# The full and preflighted native routes must also refuse a declaration in
# a dependency. They parse imports separately from the entry point.
cat >"$WORKDIR/dep.sio" <<'EOF'
extern "C" from "libd04_unknown.so" {
    fn kl14b_add(a: i64, b: i64) -> i64
}
pub fn sum() -> i64 { kl14b_add(40, 2) }
EOF
cat >"$WORKDIR/imported.sio" <<'EOF'
use dep::{sum}
fn main() with IO, Mut, Panic, Div { print_int(sum()) }
EOF
for mode in --native-compile --native-v2-compile; do
  if "$RAW" "$mode" "$WORKDIR/imported.sio" -o "$unknown_out" >"$unknown_log" 2>&1; then
    echo "madaros_kl14b_dynlink_gate: FAIL $mode accepted an imported unknown FFI library" >&2
    cat "$unknown_log" >&2
    exit 1
  fi
  if [[ -e "$unknown_out" ]] || ! grep -Fq 'unknown FFI library "libd04_unknown.so"' "$unknown_log"; then
    echo "madaros_kl14b_dynlink_gate: FAIL $mode expected the imported-library diagnostic and no ELF" >&2
    cat "$unknown_log" >&2
    exit 1
  fi
done

echo "MADAROS_KL14B_DYNLINK_GATE_OK"
