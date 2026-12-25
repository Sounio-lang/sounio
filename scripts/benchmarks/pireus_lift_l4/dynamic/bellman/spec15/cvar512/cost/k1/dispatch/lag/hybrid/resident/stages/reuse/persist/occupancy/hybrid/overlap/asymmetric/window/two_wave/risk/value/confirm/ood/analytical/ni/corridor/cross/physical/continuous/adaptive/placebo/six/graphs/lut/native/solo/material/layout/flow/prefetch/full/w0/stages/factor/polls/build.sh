#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$(git -C "$root" ls-files 'docs/*full/w0/stages/factor/factor.sha')
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{factor.sio,Cancel*.ptx,Cancel*.cubin,Fast*.cubin} .
grep -E ' (Cancel.*ptx|factor.sio)$' "$root/${ref%/*}/sources.sha" |sha256sum -c -
grep 'cubin$' "$root/$ref" |sha256sum -c -
python3 "$x/lower.py"
for name in Poll{E,F,G}{16,250}; do
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin"
done 2>assembly.txt
patch --fuzz=0 -o polls.sio factor.sio <"$x/polls.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/polls.sio" "$PWD/polls" >compile.log 2>&1
chmod +x polls
sha256sum polls Fast*.cubin Cancel*.cubin Poll*.cubin >polls.sha
sha256sum *.ptx *.sio >sources.sha
