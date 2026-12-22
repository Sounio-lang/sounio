#!/bin/bash
# Inputs are the material and resident build directories, respectively.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/Indirect*.ptx .
cp "$2"/{bank,groups,ids,panel.cubin} .
grep -E '  (ids|groups|bank|panel.cubin)$' "$2/data.sha" >inputs.sha
sha256sum -c inputs.sha
bash "$x/assemble.sh" "$1" 2>assembly.txt
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$root/benchmarks/gpu/gp2_layout_l4.sio" "$PWD/run" >compile.log 2>&1
chmod +x run
sha256sum run layout.cubin {Indirect,Compact,Column,Grouped}*.cubin >layout.sha
