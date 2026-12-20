#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
(cd "$p";sha256sum -c -) <protocol.sha
sha256sum -c freeze.sha
sha256sum -c ni.sha
generate_block(){
    set -eo pipefail
    for attempt in 1 2 3 4; do
        if tar czf - generate | slurm-live srun -p cpu-hpc -n1 -c32 --mem=2G -t 00:10:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo "$1 $SLURM_JOB_ID" >&2
OMP_NUM_THREADS=32 ./generate "$1"' gen "$1" >"tmp$1";then
            mv "tmp$1" "part$1"
            return
        fi
    done
    exit 1
}
export -f generate_block
seq 1160 4 1476 | xargs -P4 -n1 bash -c 'generate_block "$1"' block
cat $(printf 'part%s ' $(seq 1160 4 1476)) >fresh
python3 - <<'PY'
from pathlib import Path
import struct
ids=[x[0] for x in struct.iter_unpack('<18q252h',Path('fresh').read_bytes())]
assert ids==sorted(set(ids)) and len(ids)<21835
assert all(131072<=(s-7471104)%1048576<132096 for s in ids)
assert {(s-7471104)//1048576 for s in ids}==set(range(1160,1480))
Path('seeds.csv').write_text('panel,seed\n'+''.join(f'{(s-7471104)//1048576},{s}\n' for s in ids))
print(len(ids),'unique cases')
PY
cp ni.sha tested.sha
sha256sum fresh >>tested.sha
