#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
bash "$x/assemble.sh" "$1" "$2" 2>assembly.txt
ref=$(git -C "$root" ls-files 'docs/*full/w0/frozen.sha')
grep -E ' (Flow0|IndirectFlow250|IndirectStartD16|IndirectStartD250)\.cubin$' "$root/$ref" | sha256sum -c -
cp "$root/benchmarks/gpu/gp2_w0_l4.sio" base.sio
patch --fuzz=0 -o factor.sio base.sio <"$x/factor.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/factor.sio" "$PWD/factor" >compile.log 2>&1
chmod +x factor
sha256sum factor Fast*.cubin Cancel*.cubin >factor.sha
sha256sum *.ptx base.sio factor.sio >sources.sha
