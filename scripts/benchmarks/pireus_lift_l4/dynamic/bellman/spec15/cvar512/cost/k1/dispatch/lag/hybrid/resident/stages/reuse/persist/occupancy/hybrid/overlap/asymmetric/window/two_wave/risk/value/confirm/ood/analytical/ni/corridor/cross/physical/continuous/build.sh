#!/bin/bash
set -euo pipefail
l=$(cd "$(dirname "$0")" && pwd)
z=$(realpath "$1")
w=$(realpath "$2")
q=$(realpath "$3")
r=$(realpath "$4")
(cd "$z";sha256sum -c "$l/../base.sha";sha256sum -c "$q/corridor/cross/tested.sha")
(cd "$w";sha256sum -c "$l/../../source.sha")
awk '$2!="run10" && $2!="run4"' "$q/corridor/cross/tested.sha" >tested.sha
while read -r hash file; do cp "$z/$file" .; done <tested.sha
cp "$r"/RiskB{16,250}.ptx .
sha256sum -c "$l/ptx.sha"
python3 "$l/emit.py"
for kernel in {RiskB,Resident,Flow}{16,250};do
    echo "$kernel" >&2
    "$NVIDIA/bin/ptxas" -v -O3 -arch=sm_89 --maxrregcount=128 "$kernel.ptx" -o "$kernel.cubin"
done 2>assembly.txt
sha256sum -c tested.sha
python3 - "$l" "$z/run10.cpp" <<'PY'
from pathlib import Path
import sys
src=Path(sys.argv[1])
s=Path(sys.argv[2]).read_text()
def insert(key,extra):
    global s
    assert s.count(key)==1
    s=s.replace(key,extra+key)
insert('    auto batch=[&]',(src/'setup.inc').read_text())
insert('        int eligible=0',(src/'select.inc').read_text())
insert('        if(seq/48!=block)', '        current=seq;\n')
s=s[:s.index('        unsigned tile[1024]')]+(src/'timing.inc').read_text()+s[s.index('    };\n    tape.emplace_back'):]
Path('continuous.cpp').write_text(s)
PY
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I"$w" -I"$NVIDIA/include" continuous.cpp -ldl -o continuous
sha256sum continuous {Resident,Flow}{16,250}.cubin >>tested.sha
(cd "$l";sha256sum *.inc build.sh emit.py job.sh submit.sh ptx.sha design.md) >protocol.sha
