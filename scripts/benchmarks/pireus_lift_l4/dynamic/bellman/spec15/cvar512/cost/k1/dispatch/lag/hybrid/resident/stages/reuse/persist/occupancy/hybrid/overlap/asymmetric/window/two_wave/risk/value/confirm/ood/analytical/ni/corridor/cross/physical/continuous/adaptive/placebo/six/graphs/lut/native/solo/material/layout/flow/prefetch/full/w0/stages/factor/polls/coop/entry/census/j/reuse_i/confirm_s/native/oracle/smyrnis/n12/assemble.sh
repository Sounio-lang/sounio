#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
sed '/^base = alloc/,$d' "$d/../five/run.py" >run.py
sed -e '/^initial=/,$d' -e '/^B=4096/d' -e 's/scale.ptx/factor.ptx/' \
    -e '/^def kernel/i native=ptr()\ncall("ModuleLoadData",ref(native),Path("native.ptx").read_bytes())' \
    -e '/^    call(.ModuleGetFunction/i\    mod=module\n    if name.endswith("2"): mod=native\n    if name.endswith("1"): name=name[:-1]+"2"' \
    -e 's/ref(fn),module/ref(fn),mod/' "$d/../scale/timing.py" >>run.py
sed 's/rotate(range(4)/rotate(range(3)/' "$d/../p12/timing.py" >>run.py
grep -q 'ref(fn),mod,' run.py
sha256sum config.py factor.ptx native.ptx run.py pool expected.json >input.sha
tar czf bundle.tgz config.py factor.ptx native.ptx run.py pool expected.json input.sha
