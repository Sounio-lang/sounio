#!/bin/sh
# Differential gate of L1₀, the seed assembler of bootstrap root A.
#
# L1₀ is written in its own language (bootstrap/roots/sporos/l1-0.sexp). Its
# bytes are Prog.enc (asm source), computed by the specification
# formal/Sporos/Asm.lean through the compiled oracle `sporos-asm`, and are
# committed as the format-A listing bootstrap/roots/sporos/l1-0.hex. This gate:
#   1. requires the committed listing to be exactly what `sporos-asm --listing`
#      writes for the source, and `seed-a < l1-0.hex` to be exactly
#      `sporos-asm < l1-0.sexp`; the bytes `seed-a` writes are the ones run below;
#   2. checks them with `spr1_check` (Sporos.decode + Sporos.checkProg);
#   3. self-reproduction: L1₀ on `sporos_vm`, given its own source, writes its
#      own bytes;
#   4. differential: on every text of a generated corpus (l1_0_corpus.cpp),
#      L1₀ on `sporos_vm` and `sporos-asm` give the same exit code and the same
#      bytes.
# The agreement is a test, not a proof: the ∀-text theorem is separate work.
#
# Usage: bootstrap/model/l1_0_diff.sh [SEED] [N_GEN] [N_MUT]
# Environment: CXX (C++23 compiler), LAKE (lake binary), MSIZE (VM memory).
set -eu

SEED="${1:-1}"
N_GEN="${2:-400}"
N_MUT="${3:-1500}"
MSIZE="${MSIZE:-268435456}"
CXX="${CXX:-g++}"

root=$(cd "$(dirname "$0")/../.." && pwd)
src="$root/bootstrap/roots/sporos/l1-0.sexp"
listing="$root/bootstrap/roots/sporos/l1-0.hex"
title="L1-0, the seed assembler of bootstrap root A. Source of record: bootstrap/roots/sporos/l1-0.sexp"
vm="$root/bootstrap/model/sporos_vm"
chk="$root/bootstrap/model/spr1_check"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

say() { printf 'l1_0_diff: %s\n' "$*"; }
fail() { printf 'l1_0_diff: FAIL: %s\n' "$*" >&2; exit 1; }

# always rebuild (incremental): a stale oracle would test the old specification
oracle="$root/formal/.lake/build/bin/sporos-asm"
LAKE="${LAKE:-lake}"
(cd "$root/formal" && "$LAKE" build sporos-asm >/dev/null) || fail "cannot build sporos-asm"

"$oracle" < "$src" > "$work/spec.spb" || fail "the specification refuses the L1₀ source"
"$oracle" --listing "$title" < "$src" > "$work/l1-0.hex" || fail "sporos-asm --listing failed"
cmp "$work/l1-0.hex" "$listing" || fail "committed l1-0.hex is not sporos-asm --listing of l1-0.sexp"
cp "$root/bootstrap/roots/a/seed-a" "$work/seed-a"
chmod +x "$work/seed-a"
"$work/seed-a" < "$listing" > "$work/l1-0.spb" || fail "seed-a refuses l1-0.hex"
cmp "$work/l1-0.spb" "$work/spec.spb" || fail "seed-a < l1-0.hex differs from Prog.enc (asm l1-0.sexp)"
say "step 1 ok: l1-0.hex is the listing of Prog.enc (asm l1-0.sexp): $(wc -c < "$work/l1-0.spb" | tr -d ' ') bytes, sha256 $(sha256sum "$work/l1-0.spb" | cut -c1-16)"

"$chk" < "$work/l1-0.spb" || fail "spr1_check refuses the L1₀ bytecode"
say "step 2 ok: spr1_check accepts"

"$vm" "$work/l1-0.spb" "$MSIZE" < "$src" > "$work/self.spb" || fail "L1₀ refuses its own source"
cmp "$work/self.spb" "$work/l1-0.spb" || fail "L1₀ on its own source does not reproduce its bytes"
say "step 3 ok: L1₀ reproduces itself"

"$CXX" -std=c++23 -O2 -o "$work/gen" "$root/bootstrap/model/l1_0_corpus.cpp" || fail "cannot build l1_0_corpus"
"$work/gen" "$work/c" "$SEED" "$N_GEN" "$N_MUT" "$src"
n=0; acc=0; bad=0
for t in "$work"/c/*.txt; do
  n=$((n + 1))
  set +e
  "$oracle" < "$t" > "$work/o.spb"; ro=$?
  "$vm" "$work/l1-0.spb" "$MSIZE" < "$t" > "$work/v.spb"; rv=$?
  set -e
  if [ "$ro" -ne "$rv" ] || ! cmp -s "$work/o.spb" "$work/v.spb"; then
    bad=$((bad + 1))
    say "DISAGREE on $(basename "$t"): sporos-asm exit $ro ($(wc -c < "$work/o.spb" | tr -d ' ') bytes), L1₀ exit $rv ($(wc -c < "$work/v.spb" | tr -d ' ') bytes)"
    if [ -n "${KEEP:-}" ]; then mkdir -p "$KEEP"; cp "$t" "$KEEP/"; fi
  elif [ "$ro" -eq 0 ]; then
    acc=$((acc + 1))
  fi
done
[ "$bad" -eq 0 ] || fail "$bad of $n texts disagree"
say "step 4 ok: $n texts agree ($acc accepted, $((n - acc)) refused), seed $SEED"
