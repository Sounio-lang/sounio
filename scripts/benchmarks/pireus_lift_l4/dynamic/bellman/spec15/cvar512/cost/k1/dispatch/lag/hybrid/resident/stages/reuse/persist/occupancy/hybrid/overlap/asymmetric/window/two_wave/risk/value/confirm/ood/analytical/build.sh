#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
python3 "$p/geometry.py"
patch -s ood.cpp -o geo.cpp < "$p/geo.patch"
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v Geometric.ptx -o Geometric.cubin 2>assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" geo.cpp -ldl -o geo
sha256sum geo Geometric.cubin schedule.txt $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >geo.sha
sha256sum geo.sha generateNew model.json prior.json score.hpp schedule.txt policy Geometric.ptx distance.hpp >frozen.sha
(cd "$p"; sha256sum geo.patch geometry.py Geometric.ptx.in build.sh panels.sh run.sh base.sha design.md) >protocol.sha
