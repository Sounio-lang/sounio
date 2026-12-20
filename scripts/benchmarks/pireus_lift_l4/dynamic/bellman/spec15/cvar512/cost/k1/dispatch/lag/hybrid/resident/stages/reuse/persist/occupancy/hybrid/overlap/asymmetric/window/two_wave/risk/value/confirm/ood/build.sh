#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
python3 "$p/schedule.py" >schedule.txt
patch -s confirm.cpp -o ood.cpp < "$p/ood.patch"
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" ood.cpp -ldl -o ood
sha256sum ood schedule.txt $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >ood.sha
sha256sum ood.sha generateNew model.json prior.json score.hpp schedule.txt >frozen.sha
(cd "$p"; sha256sum ood.patch schedule.py build.sh panels.sh run.sh base.sha design.md) >protocol.sha
