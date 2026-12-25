#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
cp "$1"/Flow0.ptx "$2"/Indirect{StartD16,StartD250,Flow250}.ptx .
sha256sum -c "$x/inputs.sha"
python3 "$x/lower.py"
for name in Flow0 IndirectFlow250 Fast16 Fast250 IndirectStartD16 IndirectStartD250 Cancel16 Cancel250; do
    opts=()
    if [[ $name == *Flow* || $name == Fast* ]]; then opts=(--maxrregcount=128); fi
    echo "$name" >&2
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "${opts[@]}" "$name.ptx" -o "$name.cubin"
done
