#!/bin/bash
# From repository root, pass a working directory containing dev.csv.
set -euo pipefail
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic
p=$b/bellman
d=$(realpath "$1")
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
src=benchmarks/gpu/pireus_d_dynamic_l4.sio
mkdir -p "$d/final" "$d/match"
(cd "$b" && g++ -O3 -fopenmp -static bellman/panel.cpp -o "$d/panel")
"$MADAROS" --native-v2-compile "$src" "$d/host"
sed '/^fn main()/,$d' "$src" >"$d/match/fork.sio"
cat "$p/matched.sio" >>"$d/match/fork.sio"
"$MADAROS" --native-v2-compile "$d/match/fork.sio" "$d/final/host"
chmod +x "$d/host" "$d/final/host"
"$MADAROS" --emit-pireus-veto >"$d/fixed.ptx"
"$MADAROS" --emit-pireus-gram >"$d/gram.ptx"
"$MADAROS" --emit-pireus-wait >"$d/wait.ptx"
"$MADAROS" --emit-pireus-counterfactual >"$d/final/counterfactual.ptx"
cp "$b/oracle.cpp" "$p/submit.sh" "$d"
cp "$p/test.sha256" "$d/hash"
cp "$p/timing.sh" "$d/run.sh"
cp "$p/evaluate.sh" "$d/final/run.sh"
cp "$p/matched.cpp" "$d/final"
cd "$d"
python3 "$p/train.py"
cmp models.json "$p/models.json"
python3 "$p/emit.py"
g++ -O3 -static -fopenmp special.cpp -o oracle
cp *.ptx arms panel hash special.cpp submit.sh final/
sha256sum host oracle *.ptx >manifest
cd final
g++ -O3 -fopenmp -static matched.cpp -o oracle
sha256sum host oracle panel *.ptx >manifest
