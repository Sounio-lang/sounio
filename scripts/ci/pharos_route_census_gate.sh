#!/usr/bin/env bash
# Pharos route census gate.
#
# tests/pharos_live/route_census.tsv says which functions can change the
# numerical meaning of a program on the Madaros compile routes, and where they
# are called. This gate fails when the source has drifted from that table:
#
#   (a) a row's site (file:line) no longer names the row's function;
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

problems = []
sites = set()

# (a) every site names its function
for r in rows:
    path, _, lineno = r['site'].rpartition(':')
    try:
        line = src(path)[int(lineno) - 1]
    except (OSError, IndexError, ValueError):
        problems.append(f"(a) {r['site']}: cannot read this line")
        continue
    if not re.search(r'\b' + re.escape(r['function']) + r'\(', line):
        problems.append(f"(a) {r['site']}: does not call or define {r['function']}")
    sites.add(r['site'])

# (b) every peel called by opt_cleanup_function_mfi has a row
OC = 'self-hosted/ir/opt_cleanup.sio'
oc = src(OC)
start = next((i for i, l in enumerate(oc) if l.startswith('fn opt_cleanup_function_mfi(')), None)
if start is None:
    problems.append(f"(b) {OC}: fn opt_cleanup_function_mfi not found")
else:
    end = next(i for i in range(start, len(oc)) if oc[i] == '}')
    for i in range(start + 1, end):
        if oc[i].lstrip().startswith('//'):
            continue
        for m in re.finditer(r'\b(ocp_mfi_[a-z0-9_]+)\(', oc[i]):
            site = f"{OC}:{i + 1}"
            if site not in sites:
                problems.append(f"(b) {site}: peel {m.group(1)} has no census row")

# (c) module-level pass calls in the compiler drivers
PASSES = r'\b(inl_run_pass|lopt_optimize_module|tco_run_pass|opt_cleanup_module_inplace|opt_cleanup_module)\('
for path in sorted(glob.glob('self-hosted/compiler/*.sio')):
    if path.endswith('lean_single.sio'):
        continue
    lines = src(path)
    enclosing = ''
    for i, l in enumerate(lines):
        m = re.match(r'(?:pub(?:\([a-z]+\))? )?fn ([A-Za-z0-9_]+)', l)
        if m:
            enclosing = m.group(1)
            continue
        if l.lstrip().startswith('//'):
            continue
        m = re.search(PASSES, l)
        if not m:
            continue
        site = f"{path}:{i + 1}"
        if site in sites:
            continue
        if 'test' in enclosing:
            continue
        problems.append(f"(c) {site}: {m.group(1)} called in {enclosing} with no census row")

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
