#!/bin/bash
# From a copy of the W0 build, with the frozen J build and receipt.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$2/../../../../../../../frozen.sha"
cp "$1"/{Initial*.ptx,Initial*.cubin,Fast*.cubin,finalj} .
grep -E ' (Initial|Fast|finalj)' "$2/finalj.sha"|sha256sum -c -
grep ' Initial' "$2/sources.sha"|sha256sum -c -
python3 "$x/lower.py"
for f in {CoopW,Final}{16,250}; do
    echo "$f" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$f.ptx" -o "$f.cubin"
done 2>assembly.txt
sed -i 's/275253000/375253000/;s/425253000/525253000/;s/14926107+seq/24926107+1024*panel_id+seq/' w0.cpp
g++ -O3 -std=c++17 -static -I"$NVIDIA/targets/x86_64-linux/include" w0.cpp -o oracle
sha256sum $(awk '{print $2}' "$2/../../../../../../../frozen.sha") >frozen.sha
sha256sum finalj {Fast,CoopW,Initial,Final}{16,250}.cubin >reuse.sha
sha256sum w0.cpp {Initial,CoopW,Final}*.ptx >sources.sha
