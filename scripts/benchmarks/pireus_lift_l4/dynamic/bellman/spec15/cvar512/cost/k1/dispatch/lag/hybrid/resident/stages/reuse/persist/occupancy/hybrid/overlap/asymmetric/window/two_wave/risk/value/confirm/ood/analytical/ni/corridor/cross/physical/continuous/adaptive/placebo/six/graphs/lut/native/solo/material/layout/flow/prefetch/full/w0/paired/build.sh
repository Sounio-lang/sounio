#!/bin/bash
# Pass the frozen W0 build directory. Use an empty output directory.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{oracle.cpp,score.hpp,schedule.txt} .
cp "$root/benchmarks/gpu/gp2_w0_l4.sio" .
python3 "$x/../../prepare.py"
"$NVIDIA/bin/ptxas" -arch=sm_89 policy.ptx -o policy.cubin
echo 'c600a3a5c6ae1df788deb6ca0948f4997aa002bcaeb508062cb63cc5be4f4dec  policy.cubin' |sha256sum -c -
patch --fuzz=0 -o paired.sio gp2_w0_l4.sio <"$x/paired.patch"
g++ -O3 -static -I. "$x/history.cpp" -o history
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/paired.sio" "$PWD/paired" >compile.log 2>&1
chmod +x paired
sha256sum history paired policy.cubin >pair.sha
