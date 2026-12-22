#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
# 49840 resident build, frozen D worker PTX, Flow PTX, Warp PTX
cp "$1"/{data.sha,bank,groups,ids,panel.cubin} .
cp "$2"/{StartD,RetryD,FinishD}{16,250}.ptx "$3"/Flow{16,250}.ptx "$4"/NativePublish.ptx .
bash "$x/assemble.sh" "$1" 2>assembly.txt
sha256sum -c data.sha
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$root/benchmarks/gpu/gp2_material_l4.sio" "$PWD/run" >compile.log 2>&1
chmod +x run
sha256sum run {Fused,Indirect}*.cubin >extra.sha
bash "$x/count.sh"
