#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{generator,offset}.cpp .
sed -i s/983040/1015808/g offset.cpp
cp "$2"/{*.hpp,lut.cpp,spec.cpp,features.inc,inputs,expected,policy,schedule.txt,oracle.cpp} .
cp "$3"/{panel.cubin,Indirect*.cubin,Flow0.cubin} .
g++ -O3 -static -fopenmp -I. generator.cpp -o generate
python3 "$x/prepare.py"
"$NVIDIA/bin/ptxas" -arch=sm_89 policy.ptx -o policy.cubin
g++ -static -O3 -std=c++17 -I"$NVIDIA/include" full.cpp -o full
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$root/benchmarks/gpu/gp2_full_l4.sio" "$PWD/run" >compile.log 2>&1
chmod +x run
