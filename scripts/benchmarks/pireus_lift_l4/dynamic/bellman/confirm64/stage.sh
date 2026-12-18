#!/bin/bash
# Run from the repo root. Inputs are the prior Bellman build and a fresh directory.
set -euo pipefail
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman
old=$(realpath "$1")
mkdir "$2"
d=$(realpath "$2")
mkdir "$d/src"
cp "$b"/confirm64/{held.sh,speed.sh,submit.sh,frozen.sha256} "$d/src"
cp "$b/models.json" "$b/confirm64/matched.cpp" "$d"
cp "$old"/{special.cpp,8RB.ptx,gram.ptx,fixed.ptx,panel,host,oracle} "$d"
cp "$old/final/counterfactual.ptx" "$d"
cp "$old/final/host" "$d/fork"
cd "$d"
g++ -O3 -fopenmp -static matched.cpp -o matched
sha256sum -c src/frozen.sha256
