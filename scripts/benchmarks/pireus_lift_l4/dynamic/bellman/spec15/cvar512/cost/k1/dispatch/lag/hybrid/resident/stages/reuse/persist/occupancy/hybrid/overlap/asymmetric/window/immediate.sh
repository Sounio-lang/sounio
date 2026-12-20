#!/bin/bash
# Same held-out workload. Release the CTA after one final acquire instead of polling.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c tested.sha
mkdir -p immediate
cp $(awk '{print $2}' tested.sha) W*.ptx windowpanel.csv immediate/
cd immediate
python3 - <<'PY'
from pathlib import Path
for w in (32,58,116,232):
    for n in (16,250):
        f=Path(f'W{w}_{n}.ptx')
        s=f.read_text()
        i=s.index('mov.u32 %poll,128;')
        j=s.index('atom.global.add.u32 %ticket,[%offset+40]',i)
        f.write_text(s[:i]+'''ld.acquire.gpu.global.u32 %tmp,[%offset+32];
setp.ne.u32 %p,%tmp,0;
@%p bra resolved;
'''+s[j:])
PY
for f in {W32_,W58_,W116_,W232_}{16,250}; do
    echo "$f" >&2
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 --maxrregcount=128 "$f.ptx" -o "$f.cubin"
done 2>assembly.txt
sha256sum $(awk '{print $2}' ../window.sha) >window.sha
sha256sum window.sha ../generateNew >frozen.sha
cp ../protocol.sha protocol.sha
(cd "$p" && sha256sum immediate.sh) >>protocol.sha
cp window.sha tested.sha
sha256sum windowpanel >>tested.sha
# Reuse identical transfer and Slurm command from the frozen runner.
sed -n '/^tar czf/,$p' "$p/run.sh" | bash -eo pipefail
