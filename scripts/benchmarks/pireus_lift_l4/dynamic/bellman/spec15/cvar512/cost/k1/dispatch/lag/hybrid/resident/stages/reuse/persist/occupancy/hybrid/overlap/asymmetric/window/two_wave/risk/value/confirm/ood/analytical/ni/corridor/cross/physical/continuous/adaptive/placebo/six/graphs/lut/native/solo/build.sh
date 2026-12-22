#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
w=$1
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$w"/{*.hpp,lut.cpp,spec.cpp,features.inc,inputs,expected,fresh,policy,schedule.txt,NativePublish.cubin,{Flow,StartD,RetryD,FinishD}{16,250}.cubin} .
python3 "$x/oracle.py"
g++ -O3 -std=c++17 -I"$NVIDIA/include" oracle.cpp -o oracle
./oracle >oracle.log
"$NVIDIA/bin/ptxas" -arch=sm_89 "$x/panel.ptx" -o panel.cubin
sha256sum ids groups bank *.cubin >data.sha
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$root/benchmarks/gpu/gp2_resident_l4.sio" "$PWD/solo" >compile.log 2>&1
chmod +x solo
sha256sum solo >elf.sha
