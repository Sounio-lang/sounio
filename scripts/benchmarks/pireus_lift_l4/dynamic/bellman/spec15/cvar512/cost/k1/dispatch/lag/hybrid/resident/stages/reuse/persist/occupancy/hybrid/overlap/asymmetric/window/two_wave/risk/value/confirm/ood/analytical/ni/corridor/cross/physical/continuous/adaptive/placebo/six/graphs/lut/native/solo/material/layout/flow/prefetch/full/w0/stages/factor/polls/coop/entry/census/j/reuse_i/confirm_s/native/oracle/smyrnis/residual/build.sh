#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
python3 "$d/prepare.py"
python3 "$d/build.py"
for arm in fixed gated;do
    "$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/$arm.sio" "$PWD/$arm" >"$arm.log" 2>&1
    chmod +x "$arm"
    ./"$arm" <innov >"$arm.cpu" 3>"$arm.warm"
done
cmp fixed.warm gated.warm
python3 - <<'PY'
import numpy as np
bank = np.zeros((26,409),'<i8')
bank[:,:17] = np.fromfile('fixed.warm','<i8').reshape(26,17)
bank[:,408] = np.fromfile('scalar.init','<i8')
bank.tofile('warm')
PY
