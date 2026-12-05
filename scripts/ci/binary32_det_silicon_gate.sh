#!/usr/bin/env bash
# binary32_det_silicon_gate.sh -- the Lean binary32 model behind f32@Det must
# agree bit for bit with x86 silicon on adversarial vectors.
#
# Model:      formal/lean4/det/Det/Binary32.lean (RNE, DAZ, FTZ, canonical NaN)
# Checker:    formal/lean4/det/Det/Binary32Check.lean (lake exe det-binary32-check)
# Silicon:    tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp drives
#             addss/subss/mulss/vfmadd231ss with MXCSR FTZ|DAZ; it has no float
#             model of its own, so the reference is the CPU.
#
# Acceptance (written before the gate was first scored):
#   1. Tininess.afterRounding: 0 value and 0 NaN-class mismatches on every op.
#   0. The checker selftest passes: a model NaN other than 0x7FC00000 and an
#      output-only boundary match are both rejected, and an unmodelled op name is refused (6 controls).
#   2. Negative control: Tininess.beforeRounding must FAIL (rc=1) with >0
#      mismatches, every one in the tininess-boundary class (silicon gave the
#      signed minimum normal, the model the zero, and the exact value is
#      nonzero and strictly below 2^-126). A checker that
#      cannot fail here is not measuring.
#   3. NaN payload differences are reported, not failed: the contract
#      canonicalizes NaN to 0x7FC00000 and x86 does not.
#
# Usage: binary32_det_silicon_gate.sh [count-per-class] [seed]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -d "${HOME}/.elan/bin" ]]; then export PATH="${HOME}/.elan/bin:${PATH}"; fi
N="${1:-50000}"
SEED="${2:-20261130}"
fail() { echo "FAIL: $*" >&2; exit 1; }

command -v lake >/dev/null 2>&1 || fail "lake not found"
CXX="${CXX:-c++}"
command -v "$CXX" >/dev/null 2>&1 || fail "$CXX not found"
grep -qw fma /proc/cpuinfo || fail "CPU has no FMA3; cannot witness fma"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "== cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
"$CXX" -std=c++23 -O2 -mfma -Wall -Werror \
  -o "$WORK/vectors" "$REPO_ROOT/tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp" \
  || fail "oracle driver did not build"
"$WORK/vectors" "$N" "$SEED" > "$WORK/vectors.txt"
echo "== vectors: $(wc -l < "$WORK/vectors.txt") lines, sha256 $(sha256sum "$WORK/vectors.txt" | cut -d' ' -f1)"

(cd "$REPO_ROOT/formal/lean4" && lake build det-binary32-check) >"$WORK/build.log" 2>&1 \
  || { cat "$WORK/build.log" >&2; fail "lake build det-binary32-check"; }
CHECK="$REPO_ROOT/formal/lean4/.lake/build/bin/det-binary32-check"
"$CHECK" selftest || fail "checker selftest: a contract-violating model or a misclassified boundary would pass"
printf 'div 3f800000 3f800000 00000000 3f800000\n' > "$WORK/unsupported.txt"
if "$CHECK" after "$WORK/unsupported.txt" > "$WORK/unsupported.out" 2>&1; then
  fail "negative control: an unmodelled op (div) was accepted by the checker"
fi

set +e
"$CHECK" after "$WORK/vectors.txt" > "$WORK/after.txt"; rc_after=$?
"$CHECK" before "$WORK/vectors.txt" > "$WORK/before.txt"; rc_before=$?
set -e
grep -v '^diff' "$WORK/after.txt"

[[ $rc_after -eq 0 ]] || { grep '^diff' "$WORK/after.txt" >&2; fail "afterRounding model disagrees with silicon"; }
grep -q '^summary after: mismatches=0 ' "$WORK/after.txt" || fail "afterRounding summary is not mismatches=0"

[[ $rc_before -eq 1 ]] || fail "negative control: beforeRounding did not fail (rc=$rc_before)"
bad_before="$(sed -n 's/^summary before: mismatches=\([0-9]*\) .*/\1/p' "$WORK/before.txt")"
[[ "${bad_before:-0}" -gt 0 ]] || fail "negative control: beforeRounding found no mismatch"
boundary="$(grep '^before ' "$WORK/before.txt" | sed -n 's/.* boundary=\([0-9]*\) badnan=.*/\1/p' | paste -sd+ | bc)"
badnan="$(grep '^before ' "$WORK/before.txt" | sed -n 's/.* badnan=\([0-9]*\)$/\1/p' | paste -sd+ | bc)"
value="$(grep '^before ' "$WORK/before.txt" | sed -n 's/.* value=\([0-9]*\) boundary=.*/\1/p' | paste -sd+ | bc)"
nanclass="$(grep '^before ' "$WORK/before.txt" | sed -n 's/.* nanclass=\([0-9]*\) value=.*/\1/p' | paste -sd+ | bc)"
[[ "$nanclass" -eq 0 && "$badnan" -eq 0 && "$value" -eq "$boundary" ]] \
  || fail "negative control: beforeRounding mismatches outside the tininess boundary (value=$value boundary=$boundary nanclass=$nanclass)"

echo "PASS: Det.Binary32 (afterRounding) = silicon on all vectors; beforeRounding control failed with $bad_before boundary-only mismatches"
