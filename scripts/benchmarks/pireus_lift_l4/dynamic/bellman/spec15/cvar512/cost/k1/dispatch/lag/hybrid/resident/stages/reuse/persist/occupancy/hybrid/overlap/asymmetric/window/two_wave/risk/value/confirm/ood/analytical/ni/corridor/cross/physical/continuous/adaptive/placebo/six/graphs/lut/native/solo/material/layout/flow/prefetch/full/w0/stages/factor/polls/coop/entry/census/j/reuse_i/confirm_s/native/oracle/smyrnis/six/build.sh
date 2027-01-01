#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
s=$(realpath "$d/..")
o=$(realpath "$s/..")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
sed 's/fast=fast+vel+v;vel=v/fast=0;vel=0/' "$o/common.sio" >slow.sio
grep -q 'fast=0;vel=0' slow.sio
for name in bold check;do
    {
        cat slow.sio
        if [[ $name == bold ]];then
            cat "$s/bold.sio"
        else
            cat "$o/stimulus.sio"
            sed '/^fn main()/,$d' "$o/bank.sio"
            sed 's/i<383/i<26/' "$s/five/check.sio"
        fi
    } >"$name.sio"
    "$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/$name.sio" "$PWD/$name" >"$name.log" 2>&1
    chmod +x "$name"
done
./bold <bold.raw >slow.fresh
python3 - <<'PY'
import numpy as np
out = np.zeros((26,409),'<i8')
out[:,:80] = np.fromfile('slow.fresh','<i8').reshape(26,81)[:,1:]
assert not out[:,12:14].any()
out.tofile('warm')
PY
./check <warm >slow.cpu 3>/dev/null
python3 - <<'PY'
import numpy as np
out = np.fromfile('slow.cpu','<i8').reshape(26,409)
out[:,80:] = 0
out.tofile('slow')
PY
sed '/^n = 384/,$d' "$s/five/run.py" >run.py
cat "$d/launch.py" >>run.py
cp "$s/five/base.ptx" "$d/adaptive.ptx" .
