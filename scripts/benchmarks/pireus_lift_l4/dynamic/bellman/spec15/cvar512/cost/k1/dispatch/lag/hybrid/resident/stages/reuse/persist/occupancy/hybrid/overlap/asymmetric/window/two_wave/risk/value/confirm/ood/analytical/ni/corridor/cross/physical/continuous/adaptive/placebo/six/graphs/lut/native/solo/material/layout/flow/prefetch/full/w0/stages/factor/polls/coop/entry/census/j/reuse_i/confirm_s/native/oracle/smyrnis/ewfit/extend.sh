#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
sha256sum --quiet -c "$1/input.sha"
python3 - <<'PY'
import numpy as np
train = np.fromfile('training','<i8').reshape(26,292)
assert not train[:,146:].any()
train[:,32:146].tofile('train114')
PY
cp "$d/ewfit.ptx" .
cat >>run.py <<'PY'
history = alloc(Path('train114').read_bytes())
five = alloc(bytes(26*146*48))
launch('ewfit',1,32,history,six,ew,five)
save('five.gpu',five,26*146*48)
PY
