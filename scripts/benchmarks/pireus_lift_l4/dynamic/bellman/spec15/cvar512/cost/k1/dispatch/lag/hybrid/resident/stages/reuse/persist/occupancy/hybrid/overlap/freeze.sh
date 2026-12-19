#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
sed '/^int main(/,$d' "$p/../../../../../../../../../sweep.cpp" >sweep_reference.hpp
python3 "$p/emit.py"
for f in Publish {Start,Retry}{B,D}{16,250} FinishD{16,250}; do
    flags=()
    if [[ $f == *B* ]]; then flags+=(--maxrregcount=128); fi
    echo "$f" >&2
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 "${flags[@]}" "$f.ptx" -o "$f.cubin"
done 2>assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" "$p/overlap.cpp" -ldl -o overlap
sha256sum overlap Publish.cubin {Start,Retry}{B,D}{16,250}.cubin FinishD{16,250}.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >overlap.sha
sha256sum overlap.sha generateNew >frozen.sha
(cd "$p"; sha256sum overlap.cpp emit.py freeze.sh panels.sh run.sh base.sha) >protocol.sha
