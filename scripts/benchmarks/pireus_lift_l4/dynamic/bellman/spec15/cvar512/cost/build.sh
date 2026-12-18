#!/bin/bash
# Run inside the frozen CVaR build copy, with NVIDIA set to the toolkit directory.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
(cd "$p"; head -3 freeze.sha256 | sha256sum -c -)
tail -4 "$p/freeze.sha256" | sha256sum -c -
python3 "$p/layout.py"
"$NVIDIA/bin/ptxas" --version >assembly.txt
for name in Guard Stress GuardGrid StressGrid GuardClock StressClock;do
    echo "$name" >>assembly.txt
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin" 2>>assembly.txt
done
sed '/^int main(/,$d' "$p/../replay.cpp" >oracle.hpp
sed -n '/                Stat st;/,/buf\[i+256\]=/p' "$p/../replay.cpp" >features.inc
g++ -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. -I"$p/.." "$p/bench.cpp" -ldl -o bench
test "$(stat -c%s inputs)" = "$((21835*640))"
test "$(stat -c%s expected)" = "$((21835*320))"
sha256sum bench *.cubin inputs expected >manifest
