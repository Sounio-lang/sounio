#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
python3 "$x/lower.py"
"$NVIDIA/bin/ptxas" -arch=sm_89 "$x/layout.ptx" -o layout.cubin
for name in NativePublish {Flow,StartD,RetryD,FinishD}{16,250}; do
    opts=()
    if [[ $name == Flow* ]];then opts=(--maxrregcount=128);fi
    for tag in Indirect Compact Column Grouped;do
        echo "$tag$name" >&2
        "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "${opts[@]}" "$tag$name.ptx" -o "$tag$name.cubin"
    done
    cmp "Indirect$name.cubin" "$1/Indirect$name.cubin"
done
