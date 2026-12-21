#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
v=$1
w=$2
q=$3
cp "$w"/{generator.cpp,spec.cpp,*.hpp,features.inc} .
sed 's/7471104+131072/7471104+458752/' "$w/offset.cpp" >offset.cpp
g++ -O3 -static -fopenmp -I. generator.cpp -o generate
cp "$v/continuous.cpp" .
awk '$2!="continuous" && $2!~/^panel/' "$v/tested.sha" >workers.sha
while read -r hash file;do cp "$v/$file" .;done <workers.sha
sha256sum -c workers.sha
python3 "$d/fit.py" "$q" >tree.txt
python3 "$d/runner.py"
"$NVIDIA/bin/ptxas" -O3 -arch=sm_89 Adaptive.ptx -o Adaptive.cubin
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" adaptive.cpp -ldl -o adaptive
sha256sum *.cpp *.hpp *.inc Adaptive.ptx generate adaptive Adaptive.cubin >build.sha
