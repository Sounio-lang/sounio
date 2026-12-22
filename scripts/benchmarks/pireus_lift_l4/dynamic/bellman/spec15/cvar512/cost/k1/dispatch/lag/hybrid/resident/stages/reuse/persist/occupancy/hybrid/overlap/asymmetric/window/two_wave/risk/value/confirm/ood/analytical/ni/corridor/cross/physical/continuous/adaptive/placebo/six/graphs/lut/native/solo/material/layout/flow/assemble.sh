#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
python3 "$x/variants.py"
for i in {0..7};do
    echo "Flow$i" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 --maxrregcount=128 -v "Flow$i.ptx" -o "Flow$i.cubin"
done
cmp Flow0.cubin IndirectFlow16.cubin
