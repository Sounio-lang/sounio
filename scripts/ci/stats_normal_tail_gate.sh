#!/usr/bin/env bash
# Exercise module-private functions without exporting test helpers in the stdlib.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/resolve_souc.sh
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
probe() {
    local module=$1 test=$2 src="$work/probe.sio"
    cat "$module" > "$src"
    cat >> "$src" <<SIO

fn main() -> i32 with IO, Mut, Div, Panic {
    if !$test() { return 1 }
    println("PASS_$test")
    0
}
SIO
    "$SOUC_BIN" run "$src" >"$work/log" || { cat "$work/log"; return 1; }
    grep -Fx "PASS_$test" "$work/log"
}
probe stdlib/stats/inferential.sio test_mann_whitney_normal_tail
probe stdlib/stats/clinical/power_analysis.sio test_equivalence_sample_size
