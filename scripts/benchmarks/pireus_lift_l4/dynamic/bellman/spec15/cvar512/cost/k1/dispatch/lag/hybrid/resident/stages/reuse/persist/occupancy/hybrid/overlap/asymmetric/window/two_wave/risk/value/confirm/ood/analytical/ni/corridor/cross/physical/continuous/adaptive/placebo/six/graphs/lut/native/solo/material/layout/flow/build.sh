#!/bin/bash
# Use the frozen layout build and the resident data directory.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{Indirect*.cubin,inputs.sha} .
cp "$1/IndirectFlow16.ptx" base.ptx
cp "$2"/{panel.cubin,ids,groups,bank} .
sha256sum -c inputs.sha
bash "$x/assemble.sh" 2>assembly.txt
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$root/benchmarks/gpu/gp2_flow_l4.sio" "$PWD/run" >compile.log 2>&1
chmod +x run
sha256sum run Indirect*.cubin Flow?.cubin >flow.sha
