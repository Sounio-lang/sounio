#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
b=$1
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$b"/{*.hpp,features.inc,lut.cpp,spec.cpp,Warp*.ptx,routes.csv} .
cp "$b/tested.sha" frozen.sha
while read -r hash file; do cp "$b/$file" .;done <frozen.sha
sha256sum -c frozen.sha
bash "$x/emit.sh" "$root" 2>assembly.txt
cp "$x/bridge.hpp" .
python3 "$x/fixture.py"
g++ -fPIC -shared -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" fixture.cpp -ldl -o libfixture.so
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$root/benchmarks/gpu/gp2_l4.sio" "$PWD/native" >compile.log 2>&1
chmod +x native
sha256sum *.cpp *.hpp *.inc Native*.ptx routes.csv libfixture.so native Native*.cubin >build.sha
cat frozen.sha >tested.sha
sha256sum libfixture.so native Native*.cubin >>tested.sha
(cd "$x";sha256sum *.sh fixture.py bridge.hpp) >protocol.sha
(cd "$root";sha256sum self-hosted/{compiler/main,gpu/pireus_gp2_ptx}.sio stdlib/hetero/cuda_gp2.sio benchmarks/gpu/gp2_l4.sio bin/madaros-linux-x86_64) >sources.sha
