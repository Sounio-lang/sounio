#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
awk '$2!="ni"' "$1/ni.sha" >workers.sha
sha256sum -c workers.sha
patch -s ni.cpp -o corridor.cpp <"$p/runner.patch"
sed 's/7471104+panel/7471104+131072+panel/' stream.cpp >offset.cpp
g++ -O3 -static -fopenmp -I. generator.cpp -o generate
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" corridor.cpp -ldl -o ni
python3 - "$p" <<'PY'
from pathlib import Path
import sys
lut=Path('distance.hpp').read_text().split('{')[1].split('}')[0]
assert len(lut.split(','))==645
Path('Corridor.ptx').write_text((Path(sys.argv[1])/'Corridor.ptx.in').read_text().replace('DISTANCES',lut))
PY
"$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 Corridor.ptx -o Corridor.cubin 2>assembly.txt
sha256sum ni Corridor.cubin >ni.sha
cat workers.sha >>ni.sha
sha256sum generate ni.sha Corridor.ptx >freeze.sha
(cd "$p"; sha256sum base.sha runner.patch Corridor.ptx.in design.md build.sh panels.sh submit.sh) >protocol.sha
