#!/bin/bash
# From repo root, with the previously frozen spec15 build directory.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
d=$(realpath "$2")
cp "$1"/{special.cpp,fixed.ptx,Late15.ptx} "$p"/../emit.py "$p"/{instrument.py,replay.cpp,cohort.cpp} "$d"
(cd "$d"; grep -E "  (special.cpp|fixed.ptx|Late15.ptx)$" "$p/../../risk64/frozen.sha256" | sha256sum -c -)
(cd "$d"; python3 emit.py; tail -3 "$p/../manifest"|sha256sum -c -; python3 instrument.py; g++ -static -O3 -fopenmp replay.cpp -o replay; g++ -O3 -fopenmp cohort.cpp -o cohort)
ulimit -s unlimited
export SOUNIO_STDLIB_PATH=$PWD/stdlib
for name in trace guard; do
    sed '/^fn main()/,$d' benchmarks/gpu/pireus_d_dynamic_l4.sio >"$d/$name.sio"
    if [[ $name == trace ]]; then
        sed 's/while rep < 64 {/while rep < 1 {/' "$p/../trace.sio" >>"$d/$name.sio"
    else
        cat "$p/guard.sio" >>"$d/$name.sio"
    fi
    "$MADAROS" --native-v2-compile "$d/$name.sio" "$d/$name"
    chmod +x "$d/$name"
done
