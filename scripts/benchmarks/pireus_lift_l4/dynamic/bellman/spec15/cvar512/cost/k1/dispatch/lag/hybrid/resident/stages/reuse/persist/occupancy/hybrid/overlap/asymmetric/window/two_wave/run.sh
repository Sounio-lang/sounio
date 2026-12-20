#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c frozen.sha
sha256sum -c waves.sha
(cd "$p"; sha256sum -c -) <protocol.sha
python3 - <<'PY'
import struct
from pathlib import Path
def ids(name):
    return [r[0] for r in struct.iter_unpack('<18q252h',Path(name).read_bytes())]
new=ids('wavespanel')
assert new==sorted(set(new)) and set((i-7471104)//1048576 for i in new)==set(range(1850,1866))
assert not set(new).intersection(ids('fresh')+ids('holdout')+ids('prospective')+ids('newpanel')+ids('unseen')+ids('windowpanel'))
Path('wavespanel.csv').write_text('panel,seed\n'+''.join(f'{(i-7471104)//1048576},{i}\n' for i in new))
print('disjoint',len(new))
PY
cp waves.sha tested.sha
sha256sum wavespanel >>tested.sha
tar czf - $(awk '{print $2}' tested.sha) tested.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:20:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c tested.sha
mv wavespanel fresh
./waves' | tee waves.log
grep -qx PASS waves.log
