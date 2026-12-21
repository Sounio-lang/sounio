#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
m=$1
u=$2
cp "$m"/{*.hpp,features.inc,generator.cpp,spec.cpp,graphs.cpp} .
cp "$u"/{Publish,ProbeTime}.ptx .
sed 's/7471104+917504/7471104+983040/' "$m/offset.cpp" >offset.cpp
awk '$2=="graphs.cpp"' "$m/build.sha" | sha256sum -c -
awk '$2!="fresh" && $2!="graphs"' "$m/tested.sha" >workers.sha
while read -r hash file; do cp "$m/$file" .; done <workers.sha
python3 "$d/emit.py" |tee validation.txt
python3 "$d/runner.py"
for name in {,Lut,Warp,Both}{Publish,ProbeTime} Exhaustive;do
    opts=()
    if [[ "$name" == *ProbeTime ]];then opts=(--maxrregcount=128);fi
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -v -O3 -arch=sm_89 "${opts[@]}" "$name.ptx" -o "$name.cubin"
done 2>assembly.txt
sha256sum -c workers.sha
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" lut.cpp -ldl -o lut
if [[ ${3:-} != --reuse-generator ]];then
    g++ -O3 -static -fopenmp -I. generator.cpp -o generate
fi
sha256sum *.cpp *.hpp *.inc *.ptx routes.csv generate lut {Lut,Warp,Both}{Publish,ProbeTime}.cubin Exhaustive.cubin >build.sha
