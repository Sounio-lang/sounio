#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
python3 "$x/traffic.py" "$root/benchmarks/gpu/gp2_material_l4.sio"
"$root/bin/madaros-linux-x86_64" --native-v2-compile count.sio count >count.log 2>&1
chmod +x count
for p in count*Flow16.ptx; do
    "$NVIDIA/bin/ptxas" --maxrregcount=128 -arch=sm_89 "$p" -o "${p%.ptx}.cubin"
done
sha256sum count count*Flow16.cubin >count.sha
