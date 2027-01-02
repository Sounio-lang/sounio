#!/bin/bash
# Run in an empty scratch directory. Exercise the same module as the CLI.
set -euo pipefail
d=$(dirname "$(realpath "$0")")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH="$root/stdlib"
ulimit -s unlimited
cc=$(realpath "$1")
cp "$root/self-hosted/gpu/pireus12_ptx.sio" liveness.sio
cat >>liveness.sio <<'SIO'
fn main() -> i32 with IO, Mut, Div, Panic, Alloc {
    let live = p12_live(false)
    let gated = p12_live(true)
    assert(live == 61695)
    assert(gated == 65535)
    var i: i64 = 0
    while i < 16 {
        assert(p12_rank(gated,i) == i)
        if i < 8 { assert(p12_rank(live,i) == i) }
        if i >= 8 && i < 12 { assert(p12_rank(live,i) == 8) }
        if i >= 12 { assert(p12_rank(live,i) == i-4) }
        i = i + 1
    }
    gpu_emit_pireus12(false)
    0
}
SIO
"$cc" --check "$PWD/liveness.sio"
"$cc" --native-v2-compile "$PWD/liveness.sio" "$PWD/liveness" >check-build.log 2>&1
chmod +x liveness
./liveness >module.ptx
"$cc" --emit-pireus12-ptx >cli.ptx
cmp module.ptx cli.ptx
