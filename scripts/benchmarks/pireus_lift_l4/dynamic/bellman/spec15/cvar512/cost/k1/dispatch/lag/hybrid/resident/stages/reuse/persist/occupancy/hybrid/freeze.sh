#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
sed '/^int main(/,$d' "$p/../../../../../../../../sweep.cpp" >sweep_reference.hpp
python3 "$p/guard.py"
for n in 16 250; do
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 --maxrregcount=128 Guard$n.ptx -o Guard$n.cubin
done 2>hybrid-assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" "$p/hybrid.cpp" -ldl -o hybrid
sed -n '/^sed -e/,/spec.cpp >stream.cpp/p' "$p/../../../../../../../../../../fixtures.sh" | bash -e
g++ -O3 -static -fopenmp -I. "$p/../../../../../../../../fresh.cpp" -o generateNew
sha256sum hybrid Guard{16,250}.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >hybrid.sha
sha256sum hybrid.sha generateNew >frozen.sha
(cd "$p"; sha256sum hybrid.cpp guard.py freeze.sh panels.sh run.sh base.sha) >protocol.sha
