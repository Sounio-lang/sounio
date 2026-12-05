#!/usr/bin/env bash
# madaros_field_name_hash_refusal_witness_gate.sh — ADR-026 amendment (2026-11-09)
#
# Executable witness for the Stage 0 refusal, run against a current-source
# Madaros (MADAROS_RAW_BIN). field_name_hash_refused_gate.sh only measures the
# source; this one compiles programs.
#
# Negative witness: `codec` has a different index in A, B and C (1, 0, 2), and
# the receiver is the third struct slot of a local tuple, whose struct type the
# lowerer does not record, so the untyped vote ties. Measured 2026-12-05: the
# committed prebuilt Madaros (bin/madaros-linux-x86_64) builds it and prints 0
# where the program says 40. A current-source compiler must refuse it: nonzero
# exit, the reason-11 diagnostic naming `.codec` in `main`, and no output ELF.
#
# Positive witnesses: an element of a local array literal (30) and the first
# slot of a local tuple (20). Both were refused on 2026-11-09; main has since
# typed those receivers, so they must now compile and print the right field.
# tests/run-pass/field_name_collision_typed_receivers.sio must still print
# 20 7 7 5 20.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
. "$ROOT/scripts/lib/gate_assert.sh"
gate_name "madaros_field_name_hash_refusal_witness_gate"
export SOUNIO_STDLIB_PATH="$ROOT/stdlib"
unset SOUNIO_SOUC_ENGINE || true

SOUC="${SOUC:-$ROOT/bin/souc}"
RAW="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-}}"
[[ -x "$SOUC" ]] || gate_fail "souc is not executable: $SOUC"
[[ -n "$RAW" && -x "$RAW" ]] || gate_fail "MADAROS_RAW_BIN must name a current-source Madaros ELF"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/field-hash-witness.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

write_case() {
  cat >"$WORK/$1.sio" <<SIO
struct A { x: i64, codec: i64 }
struct B { codec: i64, y: i64, z: i64 }
struct C { w: i64, v: i64, codec: i64 }

fn main() -> i64 with IO, Mut, Panic, Div, Alloc {
    $2
    0
}
SIO
}

write_case tuple_slot2 'let t = (A { x: 1, codec: 20 }, B { codec: 30, y: 2, z: 3 }, C { w: 4, v: 5, codec: 40 })
    println(t.2.codec)'
write_case array_elem 'let arr = [A { x: 1, codec: 20 }, A { x: 2, codec: 30 }]
    println(arr[1].codec)'
write_case tuple_elem 'let t = (A { x: 1, codec: 20 }, 5)
    println(t.0.codec)'

build_case() {
  rm -f "$WORK/$1.elf"
  set +e
  ( ulimit -s unlimited 2>/dev/null || true
    MADAROS_RAW_BIN="$RAW" "$SOUC" compile "$WORK/$1.sio" -o "$WORK/$1.elf" ) >"$WORK/$1.log" 2>&1
  rc=$?
  set -e
}

c=tuple_slot2
build_case "$c"
if [[ "$rc" -eq 0 ]]; then
  sed -n '1,30p' "$WORK/$c.log" >&2
  gate_fail "$c: compile succeeded; a field index invented from the name was accepted"
fi
grep -q "field access(es) whose index is not in the layout table" "$WORK/$c.log" \
  || { sed -n '1,40p' "$WORK/$c.log" >&2; gate_fail "$c: refused (rc=$rc) but not with the reason-11 diagnostic"; }
grep -qF -e '- `.codec` in function `main`' "$WORK/$c.log" \
  || { sed -n '1,40p' "$WORK/$c.log" >&2; gate_fail "$c: the diagnostic does not name \`.codec\` in \`main\`"; }
[[ ! -s "$WORK/$c.elf" ]] || gate_fail "$c: an output ELF was written despite the refusal"
echo "$c: refused rc=$rc, reason 11 names .codec in main, no ELF"

for pair in array_elem:30 tuple_elem:20; do
  c="${pair%%:*}"; want_c="${pair#*:}"
  build_case "$c"
  [[ "$rc" -eq 0 ]] || { sed -n '1,30p' "$WORK/$c.log" >&2; gate_fail "$c: typed receiver refused (rc=$rc)"; }
  chmod +x "$WORK/$c.elf"
  got_c="$("$WORK/$c.elf")" || gate_fail "$c: exited nonzero"
  [[ "$got_c" == "$want_c" ]] || gate_fail "$c: printed '$got_c', want '$want_c'"
  echo "$c: typed, prints $got_c"
done

POS="$ROOT/tests/run-pass/field_name_collision_typed_receivers.sio"
set +e
( ulimit -s unlimited 2>/dev/null || true
  MADAROS_RAW_BIN="$RAW" "$SOUC" run "$POS" ) >"$WORK/pos.log" 2>&1
prc=$?
set -e
[[ "$prc" -eq 0 ]] || { sed -n '1,30p' "$WORK/pos.log" >&2; gate_fail "positive witness exited $prc"; }
want="20 7 7 5 20"
got="$(grep -E '^-?[0-9]+$' "$WORK/pos.log" | tr '\n' ' ' | sed 's/ $//')"
[[ "$got" == "$want" ]] || gate_fail "positive witness printed '$got', want '$want'"

gate_pass "untyped tuple-slot collision refused with reason 11 and no ELF; typed array/tuple elements print 30 and 20; typed collisions print $want"
echo "measured=yes"
exit 0
