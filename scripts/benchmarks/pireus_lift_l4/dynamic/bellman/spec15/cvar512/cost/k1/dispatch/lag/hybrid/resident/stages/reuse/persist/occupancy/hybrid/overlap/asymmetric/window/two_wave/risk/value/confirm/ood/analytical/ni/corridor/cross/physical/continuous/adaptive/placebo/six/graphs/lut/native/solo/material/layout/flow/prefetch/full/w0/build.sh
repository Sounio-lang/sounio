#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{*.hpp,spec.cpp,features.inc,inputs,expected,policy,schedule.txt,oracle.cpp} .
cp "$2"/{panel.cubin,Indirect*.cubin,Flow0.cubin} .
cp "$root/benchmarks/gpu/gp2_w0_l4.sio" .
echo 'dc47f143dc3edfd67ffab0503d4044fd32f5e96b8a529349a4dd12e63d1bbe17  gp2_w0_l4.sio' | sha256sum -c -
python3 "$x/oracle.py"
g++ -static -O3 -std=c++17 -I"$NVIDIA/include" w0.cpp -o oracle
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/gp2_w0_l4.sio" "$PWD/w0" >compile.log 2>&1
chmod +x w0
sha256sum inputs expected policy schedule.txt oracle w0 Flow0.cubin panel.cubin Indirect*.cubin >frozen.sha
