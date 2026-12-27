#!/usr/bin/env bash
# Audit every HR11.0 theorem with clean imports and the pinned Lean toolchain.
set -euo pipefail
cd "$(dirname "$0")/../../formal"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean --version
for module in SCSpatialReproducibleFpga SCPersistentF32 SCServiceInformation; do
    lean -o "$tmp/$module.olean" "$module.lean"
done
python3 - "$tmp" <<'PY'
from pathlib import Path
import re
import subprocess
import sys

tmp = Path(sys.argv[1])
prefix = 'Sounio.SCServiceInformation.'
names = [prefix + n for n in re.findall(r'^theorem (\w+)', Path('SCServiceInformation.lean').read_text(), re.M)]
report = [line for line in Path('AxiomReport.lean').read_text().splitlines()
          if line.startswith('#print axioms ' + prefix)]
if len(names) < 37 or report != ['#print axioms ' + name for name in names]:
    raise SystemExit('incomplete HR11.0 axiom report')
audit = tmp / 'Audit.lean'
audit.write_text('import SCServiceInformation\n' + '\n'.join(report) + '\n')
lines = subprocess.check_output(['lean', audit], text=True).splitlines()
for name, line in zip(names, lines, strict=True):
    print(line)
    if line == f"'{name}' does not depend on any axioms":
        continue
    m = re.fullmatch(re.escape(f"'{name}' depends on axioms: ") + r"\[(.+)\]", line)
    if not m or set(m[1].split(', ')) - {'propext', 'Classical.choice', 'Quot.sound'}:
        raise SystemExit(f'unexpected dependencies for {name}')
print(f'HR110_LEAN_PASS theorems={len(names)} sorryAx=0 native_decide=0')
PY
