#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/probe.sha"
sha256sum -c "$p/base.sha"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
for name in Fused GateMax16 GateSelect16 GateGatherMax16; do
    echo "$name"
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 "../$name.ptx" -o "$d/$name.cubin" 2>&1
    cmp "$name.cubin" "$d/$name.cubin"
done >baseline-assembly.txt
