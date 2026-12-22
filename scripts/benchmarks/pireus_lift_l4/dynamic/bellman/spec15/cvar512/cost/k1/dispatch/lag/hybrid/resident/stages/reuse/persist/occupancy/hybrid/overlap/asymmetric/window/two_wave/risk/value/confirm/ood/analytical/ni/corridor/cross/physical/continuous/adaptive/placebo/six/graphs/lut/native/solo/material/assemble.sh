#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
python3 "$x/specialize.py"
for name in NativePublish {Flow,StartD,RetryD,FinishD}{16,250};do
    opts=()
    if [[ $name == Flow* ]];then opts=(--maxrregcount=128);fi
    for prefix in '' Fused Indirect;do
        echo "$prefix$name" >&2
        "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "${opts[@]}" "$prefix$name.ptx" -o "$prefix$name.cubin"
    done
    cmp "$name.cubin" "$1/$name.cubin"
done
