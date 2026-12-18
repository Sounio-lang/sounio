#!/bin/bash
# From the repo root with the parent spec15 build as input.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
d=$(realpath "$2")
cp "$1"/{special.cpp,fixed.ptx,Late15.ptx} "$p/../emit.py" "$p"/{replay.cpp,score.sio} "$d"
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
sed '/^fn main()/,$d' benchmarks/gpu/pireus_d_dynamic_l4.sio >"$d/trace.sio"
sed 's/while rep < 64 {/while rep < 1 {/' "$p/../trace.sio" >>"$d/trace.sio"
cd "$d"
grep -E '  (special.cpp|fixed.ptx|Late15.ptx)$' "$p/../../risk64/frozen.sha256" | sha256sum -c -
python3 emit.py
tail -3 "$p/../manifest"|sha256sum -c -
sed 's/if(speculative \&\& a\[29\]>=a\[30\])/if(speculative \&\& (forceUndo || a[29]>=a[30]))/;s/static bool speculative;/static bool speculative,forceUndo;/' spec.cpp > diagnostic.cpp
sed 's/    setp.lt.s64 %p,%paid,%shadow; @%p bra observe;/    \/\/ unconditional rejection control/' Spec.ptx >Rollback.ptx
g++ -static -O3 -fopenmp replay.cpp -o replay
for name in trace score; do
    "$MADAROS" --native-v2-compile "$d/$name.sio" "$d/$name"
    chmod +x "$name"
done
