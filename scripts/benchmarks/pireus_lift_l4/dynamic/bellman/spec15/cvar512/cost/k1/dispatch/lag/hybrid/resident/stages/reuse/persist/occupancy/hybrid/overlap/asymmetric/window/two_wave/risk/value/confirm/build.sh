#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
python3 "$p/emit.py"
patch -s value.cpp -o confirm.cpp < "$p/confirm.patch"
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v Predict.ptx -o Predict.cubin 2>assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" confirm.cpp -ldl -o confirm
sha256sum confirm Predict.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >confirm.sha
sha256sum confirm.sha generateNew model.json prior.json score.hpp Predict.ptx >frozen.sha
(cd "$p"; sha256sum confirm.patch emit.py build.sh panels.sh run.sh base.sha design.md) >protocol.sha
