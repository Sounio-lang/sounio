#!/bin/bash
# Run from the repository root with MADAROS and the frozen risk64 build.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
d=$(realpath "$2")
cp "$src"/{panel,special.cpp,fixed.ptx,Late15.ptx} "$d"
cp "$p"/{prepare.sh,submit.sh,run.sh,matched.cpp,emit.py} "$d"
(cd "$d"; grep -E '  (panel|special.cpp|fixed.ptx|Late15.ptx)$' "$p/../risk64/frozen.sha256" | sha256sum -c -)
sed '/^fn main()/,$d' benchmarks/gpu/pireus_d_dynamic_l4.sio >"$d/trace.sio"
cat "$p/trace.sio" >>"$d/trace.sio"
ulimit -s unlimited
export SOUNIO_STDLIB_PATH=$PWD/stdlib
"$MADAROS" --native-v2-compile "$d/trace.sio" "$d/trace"
chmod +x "$d/trace"
cd "$d"
python3 emit.py
g++ -static -O3 -fopenmp matched.cpp -o matched
sha256sum trace matched Fixed16.ptx Late.ptx Spec.ptx >manifest
diff -u <(tail -3 "$p/manifest") <(tail -3 manifest)
