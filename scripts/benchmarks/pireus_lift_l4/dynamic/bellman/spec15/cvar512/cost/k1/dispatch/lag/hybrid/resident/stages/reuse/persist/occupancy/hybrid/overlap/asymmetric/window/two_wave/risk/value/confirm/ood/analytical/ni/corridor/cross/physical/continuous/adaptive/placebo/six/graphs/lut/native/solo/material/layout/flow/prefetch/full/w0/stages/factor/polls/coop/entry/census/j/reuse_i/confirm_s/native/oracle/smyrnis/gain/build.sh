#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
r=$(realpath "$d/../residual")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
bash "$r/build.sh"
# Emit both warmup traces without reading Run 2 during calibration.
sed -e 's/57,0,tmp,0)/57,0,tmp,tr)\n            send_all(4,tr+192,456)/' fixed.sio >cal.sio
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/cal.sio" "$PWD/cal" >cal.log 2>&1
chmod +x cal
python3 - <<'PY'
import numpy as np
sig = np.fromfile('innov','<i8').reshape(26,292)
sig[:,146:] = 0
sig.tofile('training')
PY
./cal <training >/dev/null 3>cal.warm 4>proposals
cmp cal.warm fixed.warm
python3 - <<'PY'
import numpy as np
x = np.fromfile('proposals','<i8').reshape(26,114)
r = np.fromfile('training','<i8').reshape(26,292)[:,32:146]
np.column_stack(((x*r).sum(1),(x*x).sum(1))).tofile('sums')
PY
cp "$d/gain.ptx" .
cat "$d/launch.py" >>run.py
