#!/usr/bin/env bash
# Exercise both sides of the former 1024-local release limit without a huge fixture.
set -euo pipefail
cd "$(dirname "$0")/../.."
export SOUC_BIN="${SOUC_BIN:-$PWD/bin/souc-lean-single-x86_64}"
source scripts/lib/resolve_souc.sh
ulimit -s 524288
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
fixture=tests/run-pass/struct_receiver_mutation.sio
for n in 1023 1024; do
    awk -v n="$n" '/var counter =/ {
        matches++
        for (i=0; i<n; i++) print "    let padding" i " = " i
    }
    { print }
    END { if (matches != 1) exit 1 }' "$fixture" > "$tmp/local$n.sio"
    "$SOUC_BIN" "$tmp/local$n.sio" "$tmp/local$n.elf" --target aarch64-linux
    test -s "$tmp/local$n.elf"
done

# A second exclusive borrow in the same argument list must still be rejected.
sed '/^fn main/,$d' "$fixture" > "$tmp/conflict.sio"
cat >> "$tmp/conflict.sio" <<'SIO'
fn pair(a: i64, b: i64) -> i64 { a + b }
fn main() -> i64 with Mut {
    var counter = Counter380 { value: 5 }
    pair(counter.bump(1), counter.bump(2))
}
SIO
if "$SOUC_BIN" "$tmp/conflict.sio" "$tmp/conflict.elf" --target aarch64-linux > "$tmp/log" 2>&1; then
    echo "Overlapping exclusive receiver loans were accepted" >&2
    exit 1
fi
grep -F 'exclusive borrow already active on receiver' "$tmp/log"
echo LEAN_SINGLE_RECEIVER_LOAN_GATE_PASS
