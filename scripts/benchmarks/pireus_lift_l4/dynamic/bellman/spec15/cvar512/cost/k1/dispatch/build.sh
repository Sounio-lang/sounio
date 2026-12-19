#!/bin/bash
# Run in the parent K1 build directory.
set -euo pipefail
z=$(cd "$(dirname "$0")" && pwd)
python3 "$z/probe.py"
for name in {Probe,Max,Select,GatherMax}16; do "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 "$name.ptx" -o "$name.cubin"; done
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$z/sweep.cpp" -ldl -o sweep
