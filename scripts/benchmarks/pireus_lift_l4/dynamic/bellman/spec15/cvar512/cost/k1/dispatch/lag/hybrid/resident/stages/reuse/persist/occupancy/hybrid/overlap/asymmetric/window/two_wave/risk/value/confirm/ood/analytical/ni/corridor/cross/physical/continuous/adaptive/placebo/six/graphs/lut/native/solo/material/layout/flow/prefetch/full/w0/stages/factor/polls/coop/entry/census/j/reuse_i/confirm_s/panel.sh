#!/bin/bash
# Run in the build root, after the ten CPU shards of this cohort finish.
set -euo pipefail
c=$1
cd "$c"
cat $(printf 'part%s ' $(seq 1500 32 1788)) >fresh
echo "$c" >cohort
python3 - "$2" "$3" <<'PY'
import csv,sys,struct
from pathlib import Path
c=int(Path("cohort").read_text())
ids=[x[0] for x in struct.iter_unpack('<18q252h',Path('fresh').read_bytes())]
assert ids==sorted(set(ids)) and 192<len(ids)<21835
assert {(s-7471104)//1048576 for s in ids}==set(range(1500,1820))
assert all(0<=(s-7471104)%1048576-1026048-4096*c<1024 for s in ids)
for old in tuple(f"w0/{j}/seeds.csv" for j in range(5)) + ('seeds.csv','../../../../../../seeds.csv'):
    assert not set(ids)&{int(r["seed"]) for r in csv.DictReader(open(Path(sys.argv[1])/old))}
for prev in Path(sys.argv[2]).glob("[0-4]/seeds.csv"):
    assert set(ids).isdisjoint(int(r["seed"]) for r in csv.DictReader(prev.open()))
Path('seeds.csv').write_text('panel,seed\n'+''.join(f'{(s-7471104)//1048576},{s}\n' for s in ids))
Path('size').write_bytes(struct.pack('<Q',(21835+len(ids))*3272))
PY
ln -sf ../build/{inputs,expected,policy,schedule.txt} .
../build/oracle "$c" >oracle.log
test "$(stat -c %s ids)" = $((22018*131072))
test "$(stat -c %s groups)" = $((22018*56))
sha256sum fresh cohort size >panel.sha
sha256sum groups bank ids oracle.log >data.sha
