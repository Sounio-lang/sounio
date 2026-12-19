#!/bin/bash
set -euo pipefail
q=$(cd "$(dirname "$0")" && pwd)
p=$(dirname "$q")
(cd "$p"; head -3 freeze.sha256 | sha256sum -c -)
tail -4 "$p/freeze.sha256" | sha256sum -c -
sha256sum -c "$q/data.sha256"
python3 "$p/layout.py"
python3 "$q/emit.py"
"$NVIDIA/bin/ptxas" --version >assembly.txt
files=()
for name in {Rank,Max,Select,GatherRank,GatherMax}{,Clock}; do
    echo "$name" >>assembly.txt
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin" 2>>assembly.txt
    files+=("$name.cubin")
done
sed '/^int main(/,$d' "$p/../replay.cpp" >oracle.hpp
sed -n '/                Stat st;/,/buf\[i+256\]=/p' "$p/../replay.cpp" >features.inc
sed '/^int main(/,$d' "$p/bench.cpp" >reference.hpp
g++ -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$q/factor.cpp" -ldl -o bench
sha256sum bench "${files[@]}" inputs expected >manifest
