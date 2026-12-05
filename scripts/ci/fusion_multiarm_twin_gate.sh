#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/lib/resolve_souc.sh
sounio_require_souc
witness=tests/run-pass/fusion_multiarm_shared_control.sio
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if ! SOUNIO_SOUC_ENGINE=madaros "$SOUC_BIN" compile "$witness" -o "$work/witness" \
    >"$work/compile.out" 2>"$work/compile.err" ||
    ! grep -q '^Madaros v' "$work/compile.out" "$work/compile.err"; then
  cat "$work/compile.out" "$work/compile.err" >&2
  echo "FAIL: expected a successful Madaros compilation" >&2
  exit 1
fi
chmod +x "$work/witness"
g++ -O2 -std=c++23 tests/oracles/fusion/multiarm_twin.cpp -o "$work/twin"

runtime_failed=0
run_program() {
  local name=$1 rc=0
  shift
  "$@" >"$work/$name.out" 2>"$work/$name.err" || rc=$?
  echo "$name exit=$rc"
  cat "$work/$name.err" >&2
  if (( rc != 0 )); then runtime_failed=1; fi
}
run_program sounio "$work/witness"
run_program twin "$work/twin"
run_program twin-seed-1 "$work/twin" 1
if (( runtime_failed )); then exit 1; fi

# Keep line terminators and spacing. A missing or malformed control line
# must fail the gate even though its bytes differ from the witness.
python3 - "$work" <<'PY'
from pathlib import Path
import re
import sys

work = Path(sys.argv[1])
counts = {}
for name in ("sounio", "twin", "twin-seed-1"):
    lines = [line for line in (work / f"{name}.out").read_bytes().splitlines(keepends=True)
             if line.startswith(b"coverage counts")]
    sys.stdout.buffer.write(name.encode() + b": " + (b"".join(lines) or b"<missing>\n"))
    if len(lines) == 1 and re.fullmatch(
        rb"coverage counts of 400000: NAIVE [0-9]+  SPLIT [0-9]+  FUSEID [0-9]+\n", lines[0]
    ):
        counts[name] = lines[0]

if len(counts) != 3:
    sys.exit("FAIL: expected one complete coverage counts line per run")

def agrees_with_witness(twin):
    return counts[twin] == counts["sounio"]

if not agrees_with_witness("twin"):
    sys.exit("FAIL: default coverage counts differ")
if agrees_with_witness("twin-seed-1"):
    sys.exit("FAIL: seed 1 reproduced the witness counts")
PY

sed -n 's|^//@ expect-stdout: ||p' "$witness" >"$work/expected"
diff -u "$work/expected" "$work/sounio.out"
echo "PASS: default coverage counts agree and Sounio stdout matches all inline expectations"
echo "PASS: negative control detected different coverage counts with twin seed 1"
