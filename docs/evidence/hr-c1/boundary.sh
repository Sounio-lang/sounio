#!/usr/bin/env bash
# Characterize the existing strict-mode failure. An UNKNOWN never counts as clearance.
set -eo pipefail
test "$(git rev-parse HEAD)" = 932d54eded455168c9eace41c572b67d9b1c0583
: "${MADAROS_RAW_BIN:?HR12 gen2}"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN"
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
set -u
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
src=examples/fpga/hr120_recover.sio
"$MADAROS_RAW_BIN" --science-boundary-closure "$src" >"$tmp/raw"
"$SOUC_BIN" check "$src" --science-boundary advisory >"$tmp/advisory" 2>&1
rc=0
"$SOUC_BIN" check "$src" --science-boundary strict >"$tmp/strict" 2>&1 || rc=$?
test "$rc" = 1
for mode in advisory strict; do
    grep -F "mode=$mode verdict=UNKNOWN" "$tmp/$mode"
    grep -F 'invalid raw AST record on report line 4' "$tmp/$mode"
done
git diff --exit-code hr-c0/main HEAD -- tools/science_boundary/attestor.py
PYTHONPATH=tools/science_boundary python3 -B - "$tmp" "$src" <<'PY'
import sys
from pathlib import Path
from attestor import load_raw_ast_closure_report
root = Path.cwd()
raw = Path(sys.argv[1])/"raw"
src = Path(sys.argv[2]).resolve()
text = raw.read_text()
if 'status\tcomplete\n' not in text or 'parse_failed\tfalse\n' not in text:
    raise ValueError(text)
for replacement, expected in [('edge_capacity\t1024\n', 1), ('', 0), ('unknown_field\t1024\n', 1)]:
    probe = raw.with_name("probe")
    probe.write_text(text.replace("edge_capacity\t1024\n", replacement))
    closure, _ = load_raw_ast_closure_report(probe, src, root)
    if len(closure.parse_failures) != expected:
        raise ValueError(closure.parse_failures)
print('HR_C1_REPRODUCED_EDGE_CAPACITY_MISMATCH')
PY
