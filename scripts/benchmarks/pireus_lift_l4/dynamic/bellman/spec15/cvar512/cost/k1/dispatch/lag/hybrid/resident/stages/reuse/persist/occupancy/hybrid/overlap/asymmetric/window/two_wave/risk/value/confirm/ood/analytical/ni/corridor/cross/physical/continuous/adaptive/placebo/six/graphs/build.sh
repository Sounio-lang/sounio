#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
m=$1
cp "$m"/{*.hpp,features.inc,generator.cpp,spec.cpp,six.cpp} .
sed 's/7471104+786432/7471104+917504/' "$m/offset.cpp" >offset.cpp
awk '$2=="six.cpp"' "$m/build.sha" |sha256sum -c -
awk '$2!="fresh" && $2!="six"' "$m/tested.sha" >workers.sha
while read -r hash file; do cp "$m/$file" .; done <workers.sha
sha256sum -c workers.sha
python3 "$d/runner.py"
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" graphs.cpp -ldl -o graphs
if [[ ${2:-} != --reuse-generator ]];then
    g++ -O3 -static -fopenmp -I. generator.cpp -o generate
fi
sha256sum *.cpp *.hpp *.inc generate graphs >build.sha
