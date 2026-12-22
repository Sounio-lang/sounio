#!/usr/bin/env bash
# Isolated audit with the pinned formal/ toolchain and fresh local imports.
set -euo pipefail
cd "$(dirname "$0")/../../formal"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
export LEAN_PATH="$tmp"
lean --version
for module in SCSpatialReproducibleFpga SCPersistentF32; do
    lean -o "$tmp/$module.olean" "$module.lean"
done
sed -nE 's/^theorem ([[:alnum:]_]+) .*/#print axioms Sounio.SCPersistentF32.\1/p' SCPersistentF32.lean > "$tmp/names"
grep '^#print axioms Sounio.SCPersistentF32\.' AxiomReport.lean > "$tmp/report"
diff -u "$tmp/names" "$tmp/report"
(echo 'import SCPersistentF32'; cat "$tmp/report") > "$tmp/audit.lean"
lean "$tmp/audit.lean" | tee "$tmp/results"
python3 - "$tmp" <<'PY'
import re, sys
from pathlib import Path
tmp = Path(sys.argv[1])
names = [line.split()[-1] for line in (tmp/'report').read_text().splitlines()]
lines = (tmp/'results').read_text().splitlines()
for name, line in zip(names, lines, strict=True):
    if line == f"'{name}' does not depend on any axioms":
        continue
    match = re.fullmatch(re.escape(f"'{name}' depends on axioms: ") + r"\[(.+)\]", line)
    if not match or set(match[1].split(', ')) - {'propext', 'Classical.choice', 'Quot.sound'}:
        raise SystemExit(f'unexpected axiom footprint for {name}: {line}')
print(f'HR104_LEAN_PASS theorems={len(names)} sorryAx=0')
PY
