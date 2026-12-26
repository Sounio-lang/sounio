#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$(git -C "$root" ls-files 'docs/*full/w0/stages/factor/polls/coop/coop.sha')
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{coop.sio,CoopW*.ptx,CoopW*.cubin,Fast*.cubin} .
grep -E ' (CoopW.*ptx|coop.sio)$' "$root/${ref%/*}/sources.sha" |sha256sum -c -
grep -E ' (Fast|CoopW).*cubin$' "$root/$ref" |sha256sum -c -
python3 "$x/lower.py"
for name in Entry{B,C}{16,250}; do
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin"
done 2>assembly.txt
"$NVIDIA/bin/ptxas" -arch=sm_89 "$x/../../../../clock.ptx" -o clock.cubin
patch --fuzz=0 -o entry.sio coop.sio <"$x/entry.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/entry.sio" "$PWD/entry" >compile.log 2>&1
chmod +x entry
sha256sum entry clock.cubin Fast*.cubin CoopW*.cubin Entry*.cubin >entry.sha
sha256sum *.ptx *.sio >sources.sha
