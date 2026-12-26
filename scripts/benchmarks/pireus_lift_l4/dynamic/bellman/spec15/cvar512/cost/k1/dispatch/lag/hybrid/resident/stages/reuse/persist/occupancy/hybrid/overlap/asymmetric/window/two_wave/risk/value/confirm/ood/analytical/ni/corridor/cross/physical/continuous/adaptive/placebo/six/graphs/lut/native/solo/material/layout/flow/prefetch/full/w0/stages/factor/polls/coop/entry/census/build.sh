#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$(git -C "$root" ls-files 'docs/*full/w0/stages/factor/polls/coop/entry/entry.sha')
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{entry.sio,CoopW*.ptx,CoopW*.cubin,Fast*.cubin,clock.cubin} "$2"/IndirectNativePublish.ptx .
grep -E ' (CoopW.*ptx|entry.sio)$' "$root/${ref%/*}/sources.sha" |sha256sum -c -
grep -E ' (Fast|CoopW|clock).*cubin$' "$root/$ref" |sha256sum -c -
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 IndirectNativePublish.ptx -o IndirectNativePublish.cubin
grep 'IndirectNativePublish.cubin' "$root/${ref%/*}/../../../../../../frozen.sha" |sha256sum -c -
python3 "$x/lower.py"
for name in TimedPublish TimedW {Initial,Repeat}{16,250}; do
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin"
done 2>assembly.txt
patch --fuzz=0 -o census.sio entry.sio <"$x/census.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/census.sio" "$PWD/census" >compile.log 2>&1
chmod +x census
sha256sum census clock.cubin Fast*.cubin CoopW*.cubin Initial*.cubin Repeat*.cubin Timed*.cubin >census.sha
sha256sum *.ptx *.sio >sources.sha
