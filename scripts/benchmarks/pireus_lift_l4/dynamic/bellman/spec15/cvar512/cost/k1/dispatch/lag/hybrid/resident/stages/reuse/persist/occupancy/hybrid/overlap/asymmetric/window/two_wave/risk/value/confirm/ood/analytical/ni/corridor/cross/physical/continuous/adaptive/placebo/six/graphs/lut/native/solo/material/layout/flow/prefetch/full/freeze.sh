#!/bin/bash
set -euo pipefail
parent=$1
awk '$2 ~ /^(Indirect.*|Flow0)\.cubin$/' "$parent/flow.sha" |sha256sum -c -
grep ' panel.cubin$' "$parent/inputs.sha" |sha256sum -c -
./full >oracle.log
python3 - "$parent" <<'PY'
import csv,sys,struct
from pathlib import Path
def seeds(p):
    return {int(r['seed']) for r in csv.DictReader(open(p))}
new=seeds('seeds.csv')
assert not new & seeds(Path(sys.argv[1])/'../../../../../../seeds.csv')
assert Path('groups').stat().st_size==22018*104
assert Path('ids').stat().st_size==22018*131072
size=Path('bank').stat().st_size
assert size==(21835+len(new))*3272
Path('size').write_bytes(struct.pack('<Q',size))
PY
sha256sum groups bank ids oracle.log >data.sha
sha256sum inputs expected fresh policy schedule.txt size full run Flow0.cubin panel.cubin policy.cubin Indirect*.cubin >frozen.sha
