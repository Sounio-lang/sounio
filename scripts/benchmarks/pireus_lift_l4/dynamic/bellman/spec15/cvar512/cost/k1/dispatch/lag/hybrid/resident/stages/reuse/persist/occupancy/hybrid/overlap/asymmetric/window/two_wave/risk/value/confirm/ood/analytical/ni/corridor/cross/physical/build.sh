#!/bin/bash
set -euo pipefail
f=$(cd "$(dirname "$0")" && pwd)
z=$(realpath "$1")
w=$(realpath "$2")
q=$(realpath "$3")
(cd "$z";sha256sum -c "$f/base.sha";sha256sum -c "$q/corridor/cross/tested.sha")
(cd "$w";sha256sum -c "$f/../source.sha")
awk '$2!="run10" && $2!="run4"' "$q/corridor/cross/tested.sha" >tested.sha
while read -r hash file; do cp "$z/$file" .; done <tested.sha
python3 - "$f" "$z/run10.cpp" <<'PYTHON'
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
insert('        unsigned tile[1024]',(src/'timing.inc').read_text())
insert('        if(seq/48!=block)', '        current=seq;\n')
Path('physical.cpp').write_text(s)
PYTHON
grep -q 'auto dispatch=' physical.cpp
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I"$w" -I"$NVIDIA/include" physical.cpp -ldl -o physical
python3 "$f/tapes.py" "$q" "$q/corridor"
sha256sum physical aux44277 aux44507 >>tested.sha
