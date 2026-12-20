#!/bin/bash
# Args: original 4-arm build, 10-arm build and the parent NI receipt
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
b=$(realpath "$1")
w=$(realpath "$2")
q=$(realpath "$3")
(cd "$b"; sha256sum -c "$q/tested.sha")
(cd "$w"; sha256sum -c "$q/corridor/tested.sha"; sha256sum -c "$x/source.sha")
awk '$2!="fresh" && $2!="ni"' "$q/corridor/tested.sha" >tested.sha
while read -r hash f; do cp "$w/$f" .; done <tested.sha
cp "$b/fresh" panel44277
cp "$w/fresh" panel44507
for arms in 4 10; do
    src=ni.cpp
    if [[ $arms == 10 ]]; then src=corridor.cpp; fi
    sed -E '
    s/^int main\(\)\{/int main(int argc,char **argv){\n    assert(argc==3);\n    int panel=atoi(argv[1]),block=atoi(argv[2]);\n    assert((panel==44277 || panel==44507) \&\& block>=0 \&\& block<4);/
    s/partitionSeed\([0-9]+\)/partitionSeed(panel==44277?1129387:1247651)/
    /for\(int seq:order\)\{/a\        if(seq\/48!=block)continue;
    s/rng.seed\([0-9]+\+seq\);orderSeed.seed\([0-9]+\+seq\);/rng.seed((panel==44277?31265102:33245100)+seq);orderSeed.seed((panel==44277?4129912:4431920)+seq);/
    ' "$w/$src" >"run$arms.cpp"
    grep -q 'if(seq/48!=block)' "run$arms.cpp"
    g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I"$w" -I"$NVIDIA/include" "run$arms.cpp" -ldl -o "run$arms"
done
sha256sum run4 run10 panel44277 panel44507 >>tested.sha
sha256sum -c tested.sha
(cd "$x";sha256sum build.sh design.md source.sha job.sh submit.sh) >protocol.sha
