#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$root/benchmarks/gpu/gp2_w0_l4.sio" base.sio
patch --fuzz=0 -o stages.sio base.sio <"$x/stages.patch"
"$NVIDIA/bin/ptxas" -arch=sm_89 "$x/clock.ptx" -o clock.cubin
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/stages.sio" "$PWD/stages" >compile.log 2>&1
chmod +x stages
sha256sum stages clock.cubin >stages.sha
