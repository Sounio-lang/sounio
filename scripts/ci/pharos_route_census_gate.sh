#!/usr/bin/env bash
# Pharos route census gate.
#
# tests/pharos_live/route_census.tsv says which functions can change the
# numerical meaning of a program on the Madaros compile routes, and where they
# are called. This gate fails when the source has drifted from that table:
#
#   (a) a row's site (file:enclosing function) no longer calls or defines the
#       row's function the number of times the table says;
#   (b) opt_cleanup_function_mfi calls an ocp_mfi_* peel that has no row;
#   (c) a compiler driver calls a module-level optimiser pass at a site that
#       has no row and is not inside a test function.
#
# It reads source only. It does not build or run the compiler.
#
# Usage: bash scripts/ci/pharos_route_census_gate.sh [--tsv PATH]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "pharos_route_census_gate"

TSV="tests/pharos_live/route_census.tsv"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tsv) TSV="$2"; shift 2 ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done
[[ -f "${TSV}" ]] || gate_fail "census table not found: ${TSV}"
command -v python3 >/dev/null 2>&1 || gate_fail "python3 not found"

rc=0
python3 - "${TSV}" <<'PY' || rc=$?
import re, sys, glob
from collections import Counter

tsv = sys.argv[1]
rows = []
with open(tsv) as f:
    header = f.readline().rstrip('\n').split('\t')
    want = ['pass_id', 'name', 'function', 'site', 'route', 'guard',
            'float_capable', 'ceiling_grade', 'basis']
    if header != want:
        print(f"census header is {header}, expected {want}")
        sys.exit(1)
    for n, line in enumerate(f, start=2):
        line = line.rstrip('\n')
        if not line:
            continue
        cols = line.split('\t')
        if len(cols) != len(want):
            print(f"{tsv}:{n}: {len(cols)} columns, expected {len(want)}")
            sys.exit(1)
        rows.append(dict(zip(want, cols)))

cache = {}
def src(path):
    if path not in cache:
        with open(path, encoding='utf-8', errors='replace') as fh:
            cache[path] = fh.read().split('\n')
    return cache[path]

FN_AT_COL0 = re.compile(r'(?:pub(?:\([a-z]+\))? )?fn ([A-Za-z0-9_]+)')

def calls(path, callee_re):
    """Count (enclosing top-level fn, callee) over non-comment lines of path."""
    out = Counter()
    enclosing = ''
    for l in src(path):
        m = FN_AT_COL0.match(l)
        if m:
            enclosing = m.group(1)
            continue
        if l.lstrip().startswith('//'):
            continue
        for m in re.finditer(callee_re, l):
            out[(enclosing, m.group(1))] += 1
    return out

problems = []
# A site is file:enclosing_function. Line numbers are not part of the table:
# they move with every edit of these files, and a gate keyed on them fails on
# changes that have nothing to do with the route.
want_rows = Counter()
for r in rows:
    path, _, enclosing = r['site'].rpartition(':')
    want_rows[(path, enclosing, r['function'])] += 1

# (a) every row exists in the source
for (path, enclosing, fn), n in sorted(want_rows.items()):
    try:
        lines = src(path)
    except OSError:
        problems.append(f"(a) {path}: cannot read")
        continue
    if enclosing == fn:
        pat = re.compile(r'\s*(?:pub(?:\([a-z]+\))? )?fn ' + re.escape(fn) + r'\b')
        if not any(pat.match(l) for l in lines):
            problems.append(f"(a) {path}: fn {fn} is not defined here")
        continue
    have = calls(path, r'\b(' + re.escape(fn) + r')\(')[(enclosing, fn)]
    if have != n:
        problems.append(f"(a) {path}: {enclosing} calls {fn} {have} time(s), the census has {n} row(s)")

# (b) every peel called by opt_cleanup_function_mfi has a row
OC = 'self-hosted/ir/opt_cleanup.sio'
DRIVER = 'opt_cleanup_function_mfi'
peels = {k[1]: v for k, v in calls(OC, r'\b(ocp_mfi_[a-z0-9_]+)\(').items() if k[0] == DRIVER}
if not peels:
    problems.append(f"(b) {OC}: fn {DRIVER} not found or calls no peel")
for peel, have in sorted(peels.items()):
    n = want_rows[(OC, DRIVER, peel)]
    if n == 0:
        problems.append(f"(b) {OC}: {DRIVER} calls peel {peel}, which has no census row")

# (c) module-level pass calls in the compiler drivers
PASSES = r'\b(inl_run_pass|lopt_optimize_module|tco_run_pass|opt_cleanup_module_inplace|opt_cleanup_module)\('
for path in sorted(glob.glob('self-hosted/compiler/*.sio')):
    if path.endswith('lean_single.sio'):
        continue
    for (enclosing, callee), have in sorted(calls(path, PASSES).items()):
        if 'test' in enclosing:
            continue
        n = want_rows[(path, enclosing, callee)]
        if n != have:
            problems.append(f"(c) {path}: {enclosing} calls {callee} {have} time(s), the census has {n} row(s)")

if problems:
    for p in problems:
        print(p)
    sys.exit(1)
print(f"rows={len(rows)}")
PY

if [[ "${rc}" -ne 0 ]]; then
  gate_fail "the route census does not match the source; see the lines above"
fi
echo "PHAROS_ROUTE_CENSUS_GATE_OK table=${TSV}"
gate_pass "pharos_route_census_gate"
