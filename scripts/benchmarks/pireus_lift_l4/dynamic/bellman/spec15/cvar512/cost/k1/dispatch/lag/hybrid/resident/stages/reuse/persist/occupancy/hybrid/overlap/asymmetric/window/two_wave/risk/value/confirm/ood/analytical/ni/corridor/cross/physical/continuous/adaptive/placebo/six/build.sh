#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
m=$1
cp "$m"/{*.hpp,features.inc,generator.cpp,spec.cpp,factor.cpp} .
sed 's/7471104+589824/7471104+786432/' "$m/offset.cpp" >offset.cpp
awk '$2=="factor.cpp"' "$m/build.sha" |sha256sum -c -
awk '$2!="fresh" && $2!="factor"' "$m/tested.sha" >workers.sha
while read -r hash file; do cp "$m/$file" .; done <workers.sha
sha256sum -c workers.sha
python3 "$d/runner.py"
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" six.cpp -ldl -o six
if [[ ${2:-} != --reuse-generator ]];then
    g++ -O3 -static -fopenmp -I. generator.cpp -o generate
fi
sha256sum *.cpp *.hpp *.inc generate six >build.sha
