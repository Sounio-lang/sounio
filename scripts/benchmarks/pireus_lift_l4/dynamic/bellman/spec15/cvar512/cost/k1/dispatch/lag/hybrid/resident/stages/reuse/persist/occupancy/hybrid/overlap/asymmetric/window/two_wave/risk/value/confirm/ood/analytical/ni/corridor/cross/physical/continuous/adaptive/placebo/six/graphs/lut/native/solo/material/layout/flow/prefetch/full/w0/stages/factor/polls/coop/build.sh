#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$(git -C "$root" ls-files 'docs/*full/w0/stages/factor/polls/polls.sha')
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
cp "$1"/{polls.sio,PollG*.ptx,PollG*.cubin,PollE*.cubin,Fast*.cubin} .
grep -E ' (PollG.*ptx|polls.sio)$' "$root/${ref%/*}/sources.sha" |sha256sum -c -
grep -E ' (Fast|Poll[EG]).*cubin$' "$root/$ref" |sha256sum -c -
python3 "$x/lower.py"
for name in Coop{W,X,T}{16,250}; do
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin"
done 2>assembly.txt
patch --fuzz=0 -o coop.sio polls.sio <"$x/coop.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/coop.sio" "$PWD/coop" >compile.log 2>&1
chmod +x coop
sha256sum coop Fast*.cubin Poll*.cubin Coop*.cubin >coop.sha
sha256sum *.ptx *.sio >sources.sha
