#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$(git -C "$root" ls-files 'docs/*full/w0/stages/factor/polls/coop/entry/census/j/finalj.sha')
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{Initial*.cubin,Fast*.cubin,finalj.sio} "$2"/IndirectRetryD{16,250}.ptx .
grep ' finalj.sio$' "$root/${ref%/*}/sources.sha" |sha256sum -c -
grep -E ' (Fast|Initial).*cubin$' "$root/$ref" |sha256sum -c -
for name in IndirectRetryD{16,250}; do
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 "$name.ptx" -o "$name.cubin"
done
grep 'IndirectRetryD' "$root/${ref%/*}/../../../../../../../frozen.sha" |sha256sum -c -
python3 "$x/lower.py"
for name in Tail*.ptx Merged*.ptx; do
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name" -o "${name%.ptx}.cubin"
done 2>assembly.txt
patch --fuzz=0 -o waves.sio finalj.sio <"$x/waves.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/waves.sio" "$PWD/waves" >compile.log 2>&1
chmod +x waves
sha256sum waves Fast*.cubin Initial*.cubin Tail*.cubin Merged*.cubin >waves.sha
sha256sum *.ptx *.sio >sources.sha
