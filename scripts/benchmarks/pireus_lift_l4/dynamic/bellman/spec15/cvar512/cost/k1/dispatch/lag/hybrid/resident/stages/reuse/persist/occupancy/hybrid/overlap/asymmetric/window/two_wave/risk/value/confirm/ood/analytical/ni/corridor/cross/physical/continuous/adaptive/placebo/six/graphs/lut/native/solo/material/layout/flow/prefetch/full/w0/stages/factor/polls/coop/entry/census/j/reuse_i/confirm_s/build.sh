#!/bin/bash
# Run in a copy of the published reuse_i build.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH="$root/stdlib"
ulimit -s unlimited
sha256sum -c "$2/reuse.sha" "$2/frozen.sha" "$2/sources.sha"
cp "$1/finalj.sio" .
grep ' finalj.sio$' "$2/../sources.sha" |sha256sum -c -
patch --fuzz=0 -o confirm.sio finalj.sio <"$x/confirm.patch"
sed -i 's/375253000/475253000/;s/525253000/625253000/;s/24926107/34926107/' w0.cpp
g++ -O3 -std=c++17 -static -I"$NVIDIA/targets/x86_64-linux/include" w0.cpp -o oracle
sha256sum $(awk '{print $2}' "$2/frozen.sha") >frozen.sha
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/confirm.sio" "$PWD/confirm" >compile.log 2>&1
chmod +x confirm
sha256sum confirm {Fast,Initial,Final}{16,250}.cubin >confirm.sha
sha256sum confirm.sio w0.cpp >sources.sha
