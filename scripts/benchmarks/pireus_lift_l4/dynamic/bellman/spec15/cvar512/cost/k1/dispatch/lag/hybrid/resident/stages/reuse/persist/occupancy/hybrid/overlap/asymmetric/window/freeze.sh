#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
python3 "$p/emit.py"
for f in {W32_,W58_,W116_,W232_,Rescue}{16,250}; do
    flags=(--maxrregcount=128)
    echo "$f" >&2
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 "${flags[@]}" "$f.ptx" -o "$f.cubin"
done 2>assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" "$p/window.cpp" -ldl -o window
sha256sum window {W32_,W58_,W116_,W232_,Rescue}{16,250}.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >window.sha
sha256sum window.sha generateNew >frozen.sha
(cd "$p"; sha256sum window.cpp emit.py freeze.sh panels.sh run.sh base.sha) >protocol.sha
