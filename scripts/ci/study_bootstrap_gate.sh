#!/usr/bin/env bash
# Verify the affected checker units before the Slurm self-hosting run.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for unit in dependent evidence_rules;do
    "$SOUC_BIN" check "self-hosted/check/$unit.sio" >"$tmp/check.log" 2>&1 || { tail -20 "$tmp/check.log";exit 1; }
    grep -Fx 'check: OK' "$tmp/check.log"
done
# The constraint tests are private to the checker unit.
cp self-hosted/check/dependent.sio "$tmp/probe.sio"
cat >>"$tmp/probe.sio" <<'SIO'

fn main() -> i64 with Mut, Div, Panic, IO {
    if !test_dep_constraint_equal_ok() { return 1 }
    if !test_dep_constraint_equal_fail() { return 2 }
    if !test_dep_constraint_less_than() { return 3 }
    if !test_dep_constraint_less_than_fail() { return 4 }
    if !test_dep_constraint_non_zero() { return 5 }
    if !test_dep_constraint_non_zero_fail() { return 6 }
    if !test_dep_constraint_positive() { return 7 }
    if !test_dep_constraint_greater_eq() { return 8 }
    var ctx = dep_context_new()
    let a = dep_term_int(&!ctx,5)
    dep_add_constraint(&!ctx,99,a,a,1)
    if dep_check_constraints(&!ctx) { return 9 }
    print("CONSTRAINTS_OK\n")
    0
}
SIO
for arch in host arm;do
    opts=() run=()
    if [[ $arch == arm ]];then opts=(--target aarch64-linux);run=(qemu-aarch64);fi
    "$SOUC_BIN" build "$tmp/probe.sio" "${opts[@]}" -o "$tmp/$arch" >"$tmp/build.log" 2>&1 || { tail -16 "$tmp/build.log";exit 1; }
    timeout 20 "${run[@]}" "$tmp/$arch" | grep -Fx CONSTRAINTS_OK
done
