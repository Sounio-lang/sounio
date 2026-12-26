#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$(git -C "$root" ls-files 'docs/*full/w0/stages/factor/polls/coop/entry/census/census.sha')
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{Initial*.ptx,Initial*.cubin,CoopW*.cubin,Fast*.cubin} "$2/factor.sio" .
grep ' factor.sio$' "$root/${ref%/*}/../../../../sources.sha" |sha256sum -c -
grep ' Initial.*ptx$' "$root/${ref%/*}/sources.sha" |sha256sum -c -
grep -E ' (Fast|CoopW|Initial).*cubin$' "$root/$ref" |sha256sum -c -
python3 "$x/lower.py"
for name in Final16 Final250; do
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin"
done 2>assembly.txt
patch --fuzz=0 -o finalj.sio factor.sio <"$x/finalj.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/finalj.sio" "$PWD/finalj" >compile.log 2>&1
chmod +x finalj
sha256sum finalj Fast*.cubin CoopW*.cubin Initial*.cubin Final*.cubin >finalj.sha
sha256sum *.ptx *.sio >sources.sha
