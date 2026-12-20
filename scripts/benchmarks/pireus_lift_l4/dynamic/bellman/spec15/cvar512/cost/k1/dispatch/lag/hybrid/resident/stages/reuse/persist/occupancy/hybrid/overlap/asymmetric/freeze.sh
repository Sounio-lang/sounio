#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
python3 "$p/emit.py"
for f in Veto {Wave,Resume}{16,250}; do
    flags=()
    if [[ $f != Veto ]]; then flags+=(--maxrregcount=128); fi
    echo "$f" >&2
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 "${flags[@]}" "$f.ptx" -o "$f.cubin"
done 2>assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" "$p/asym.cpp" -ldl -o asym
sha256sum asym Veto.cubin {Wave,Resume}{16,250}.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >asym.sha
sha256sum asym.sha generateNew >frozen.sha
(cd "$p"; sha256sum asym.cpp emit.py freeze.sh panels.sh run.sh base.sha) >protocol.sha
