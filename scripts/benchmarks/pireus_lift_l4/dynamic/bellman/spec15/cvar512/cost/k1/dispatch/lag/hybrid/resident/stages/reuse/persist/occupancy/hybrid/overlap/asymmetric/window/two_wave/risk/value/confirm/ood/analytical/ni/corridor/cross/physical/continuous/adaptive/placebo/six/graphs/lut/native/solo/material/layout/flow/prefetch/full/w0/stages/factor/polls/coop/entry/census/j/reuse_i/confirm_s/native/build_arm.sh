#!/bin/bash
# Run from a fresh build directory on an x86-64 build node.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
ref=14c61f4ab3651559b43e8b1a114df5365e9527c0
test ! -e self-hosted && test ! -e stdlib || exit 2
git -C "$root" archive "$ref" self-hosted stdlib bin/souc-lean-single-x86_64 | tar xf -
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
ulimit -s unlimited
./bin/souc-lean-single-x86_64 self-hosted/compiler/main.sio madaros >build.log 2>&1
if grep -q '^error' build.log; then tail -30 build.log; exit 1; fi
chmod +x madaros
cp "$root"/stdlib/hetero/{gp2_startd,cuda_exec}.sio stdlib/hetero/
cp "$1/confirm.sio" "$root/benchmarks/gpu/gp2_w0_l4.sio" .
python3 "$here/host.py" --arch aarch64 --startd "${2:-auto}"
mv mirror.sio mirror-arm.sio
cp "$here"/{arm_abi,loader}.sio .
for f in arm_abi mirror-arm deploy loader;do
    ./madaros --native-v2-compile "$PWD/$f.sio" "$PWD/$f" --target aarch64-linux >"$f.log" 2>&1
    chmod +x "$f"
done
sha256sum bin/souc-lean-single-x86_64 madaros arm_abi mirror-arm deploy loader *.sio >arm.sha
