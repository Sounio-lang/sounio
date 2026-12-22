#!/bin/bash
# Compile the same backend function with a narrow entry for the pinned bootstrap.
set -euo pipefail
root=$1
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
for name in Publish ProbeTime; do
    profile=false
    opts=()
    if [[ "$name" == ProbeTime ]];then profile=true;opts=(--maxrregcount=128);fi
    cat "$root/self-hosted/gpu/pireus_gp2_ptx.sio" >emit.sio
    echo "fn main() with IO { gpu_emit_gp2_warp($profile) }" >>emit.sio
    "$root/bin/madaros-linux-x86_64" --native-v2-compile emit.sio emit >emit.log 2>&1
    chmod +x emit
    ./emit >"Native$name.ptx"
    cmp "Native$name.ptx" "Warp$name.ptx"
    "$NVIDIA/bin/ptxas" -v -O3 -arch=sm_89 "${opts[@]}" "Native$name.ptx" -o "Native$name.cubin"
    cmp "Native$name.cubin" "Warp$name.cubin"
done
