#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
python3 "$p/train.py" "$1"
python3 "$p/emit.py"
patch -s waves.cpp -o risk.cpp < "$p/risk.patch"
for f in Predict {RiskB,ContinueB}{16,250}; do
    echo "$f" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 --maxrregcount=128 -O3 -v "$f.ptx" -o "$f.cubin"
done 2>assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" risk.cpp -ldl -o risk
sha256sum risk Predict.cubin {RiskB,ContinueB}{16,250}.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >risk.sha
sha256sum risk.sha generateNew model.json score.hpp Predict.ptx >frozen.sha
(cd "$p"; sha256sum risk.patch train.py emit.py freeze.sh panels.sh run.sh base.sha) >protocol.sha
