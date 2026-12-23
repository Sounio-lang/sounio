#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$root/benchmarks/gpu/gp2_full_l4.sio" base.sio
patch -o gp2_counter_l4.sio base.sio <"$x/counter.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/gp2_counter_l4.sio" "$PWD/counter" >compile.log 2>&1
chmod +x counter
sha256sum base.sio gp2_counter_l4.sio counter >counter.sha
