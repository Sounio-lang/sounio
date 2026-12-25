#!/bin/bash
# The run directory already contains board and both full native vector files.
set -euo pipefail
a=$(dirname "$(realpath "$0")")
build=$(realpath "$1")
sim=$(realpath "$2")
run=$(realpath "$3")
inputs=$(realpath "$4")
cd "$run"
test ! -e resident.hw.xclbin
python3 -B "$a/route.py" "$build" "$sim" > route.json
python3 - "$inputs" <<'PY'
import json
import hashlib
import sys
from pathlib import Path
hashes = {name:sha for sha,name in map(str.split,Path(sys.argv[1]).read_text().splitlines())}
route = json.loads(Path('route.json').read_text())
for name, sha in route['linked'].items():
    if name.endswith('.cpp') and hashes[name]!=sha:
        raise ValueError(name)
for name in ("v16.txt","v32.txt"):
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=hashes[name]:
        raise ValueError(name)
Path('uuid').write_text(route['uuid']+'\n')
PY
cp "$build/resident.hw.xclbin" .
sha256sum -c "$build/bit.sha256"
sha256sum resident.hw.xclbin board v16.txt v32.txt uuid > device.sha256
