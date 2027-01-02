#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
sed '/^base = alloc/,$d' "$d/../five/run.py" >run.py
sed -e '/^initial=/,$d' -e '/^B=4096/d' -e 's/scale.ptx/factor.ptx/' "$d/../scale/timing.py" >>run.py
cat "$d/timing.py" >>run.py
cp "$d/config.py" .
sha256sum config.py factor.ptx run.py pool expected.json >input.sha
tar czf bundle.tgz config.py factor.ptx run.py pool expected.json input.sha
