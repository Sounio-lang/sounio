#!/bin/bash
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
for steps in 16 250;do
    control=false
    if [[ $steps == 250 ]];then control=true;fi
    for path in Initial Final;do
        fallback=false
        if [[ $path == Initial ]];then fallback=true;fi
        cat "$root/self-hosted/gpu/pireus_gp2_startd.sio" >emit.sio
        echo "fn main() with IO { gpu_emit_gp2_startd($control,$fallback) }" >>emit.sio
        "$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/emit.sio" "$PWD/emit" >emit.log 2>&1
        chmod +x emit
        ./emit >"$path$steps.ptx"
        cmp "$path$steps.ptx" "$1/$path$steps.ptx"
    done
done
