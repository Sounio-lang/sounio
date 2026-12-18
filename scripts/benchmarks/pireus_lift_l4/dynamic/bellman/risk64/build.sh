#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
b=$(dirname "$p")
old=$(realpath "$1")
d=$(realpath "$2")
mkdir -p "$d/src"
cp "$old"/{dev.csv,wait.ptx,host,panel,fixed.ptx} "$d/"
cp "$old"/final/counterfactual.ptx "$d/"
cp "$old"/final/host "$d/fork"
cp "$b/../oracle.cpp" "$p/matched.cpp" "$d/"
cp "$p"/{held.sh,speed.sh} "$b/confirm64/submit.sh" "$d/src/"
cd "$d"
export PYTHONDONTWRITEBYTECODE=1
python3 "$p/fit.py"
python3 "$b/emit.py"
cmp 8RB.ptx "$old/8RB.ptx"
g++ -static -O3 -fopenmp special.cpp -o oracle
g++ -O3 -fopenmp -static matched.cpp -o matched
for i in 1 2 3; do MODEL=$i ./oracle probe-tests; done
sha256sum models.json special.cpp *.ptx host oracle panel fork matched >src/frozen.sha256
if [[ -f "$p/frozen.sha256" ]]; then cmp "$p/frozen.sha256" src/frozen.sha256; fi
