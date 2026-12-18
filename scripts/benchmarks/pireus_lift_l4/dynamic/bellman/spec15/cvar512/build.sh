#!/bin/bash
# From the repo root with the spec15 output directory as first argument.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
d=$(realpath "$2")
(cd "$p"; sha256sum -c freeze.sha256)
cp "$1"/{special.cpp,panel,Late15.ptx,fixed.ptx} "$p/../emit.py" "$p/../factor512/adapt.py" "$p"/{replay.cpp,kernel.py,run.sh} "$d"
sed '/^fn main()/,$d' benchmarks/gpu/pireus_d_dynamic_l4.sio >"$d/trace.sio"
sed '/^fn main()/,$d' "$p/../diagnostic/guard.sio" >>"$d/trace.sio"
sed '/^fn main()/,$d' "$p/../forced/guard.sio" >>"$d/trace.sio"
cat "$p/../factor512/flags.sio" >>"$d/trace.sio"
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
cd "$d"
grep -E '  (panel|special.cpp|fixed.ptx|Late15.ptx)$' "$p/../../risk64/frozen.sha256" | sha256sum -c -
python3 emit.py
tail -3 "$p/../manifest"|sha256sum -c -
python3 adapt.py "$p/.."
python3 kernel.py
g++ -O3 -static -fopenmp replay.cpp -o replay
"$MADAROS" --native-v2-compile "$d/trace.sio" "$d/trace"
chmod +x trace
sha256sum trace replay Fixed16.ptx Guard.ptx Stress.ptx >manifest
