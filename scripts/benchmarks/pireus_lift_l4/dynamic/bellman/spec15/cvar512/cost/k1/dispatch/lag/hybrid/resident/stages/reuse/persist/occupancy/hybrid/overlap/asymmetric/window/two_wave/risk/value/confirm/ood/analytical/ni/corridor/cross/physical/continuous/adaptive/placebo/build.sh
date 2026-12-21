#!/bin/bash
set -euo pipefail
j=$(cd "$(dirname "$0")" && pwd)
b=$1
v=$2
r=$3
cp "$b"/{*.hpp,features.inc,generator.cpp,spec.cpp,adaptive.cpp,Adaptive.ptx} .
sed 's/7471104+458752/7471104+589824/' "$b/offset.cpp" >offset.cpp
cp "$r/Publish.ptx" "$v"/{Flow16,RiskB16}.ptx .
awk '$2!="fresh" && $2!="adaptive"' "$b/tested.sha" >workers.sha
while read -r hash file; do cp "$b/$file" .; done <workers.sha
sha256sum -c workers.sha
python3 "$j/stamp.py"
python3 "$j/runner.py"
for name in ProbeTime Flow16Time RiskB16Time;do
    "$NVIDIA/bin/ptxas" -O3 -arch=sm_89 --maxrregcount=128 "$name.ptx" -o "$name.cubin"
done
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" factor.cpp -ldl -o factor
g++ -O3 -static -fopenmp -I. generator.cpp -o generate
sha256sum *.cpp *.hpp *.inc *.ptx generate factor *Time.cubin >build.sha
