#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
if [[ $1 == dev ]]; then
    dev=1
    python3 -c 'import json; json.dump(dict(lut=json.load(open("prior.json"))["lut"],tree=dict(score=0,action=0)),open("model.json","w"))'
else
    dev=0
    python3 "$p/train.py" "$1"
fi
python3 "$p/emit.py"
patch -s risk.cpp -o value.cpp < "$p/value.patch"
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v Predict.ptx -o Predict.cubin 2>assembly.txt
g++ -DDEVELOP=$dev -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" value.cpp -ldl -o value
sha256sum value Predict.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >value.sha
sha256sum value.sha generateNew model.json score.hpp Predict.ptx >frozen.sha
(cd "$p"; sha256sum value.patch emit.py build.sh panels.sh run.sh base.sha; if [[ $dev == 0 ]]; then sha256sum train.py; fi) >protocol.sha
