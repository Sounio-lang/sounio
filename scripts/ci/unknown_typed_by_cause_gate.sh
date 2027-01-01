#!/usr/bin/env bash
# Pillar III Gate (Year-2): Unknown<Cause> Typed Ignorance + 51-Bit IEEE-754 Quiet-NaN
# Payloads + Real Cleveland (N=303) Multi-Cause Missingness & Sounio/C++23 Parity.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "unknown_typed_by_cause_gate"

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_NV2_HANDLE_LOG2 MADAROS_STACK_KB || true

[[ -x "${REPO_ROOT}/bin/souc" ]] || gate_fail "bin/souc not executable"
CXX_BIN="${CXX:-g++}"
command -v "${CXX_BIN}" >/dev/null 2>&1 || gate_fail "C++ compiler not found: ${CXX_BIN}"

DATA="datasets/san_real_patient/processed.cleveland.data"
[[ -r "${DATA}" ]] || gate_fail "missing dataset: ${DATA}"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

./bin/souc check demos/year2_four_pillars/unknown_typed_by_cause.sio > "${TMP}/unk.check.log" 2>&1 \
  || { cat "${TMP}/unk.check.log" >&2; gate_fail "souc check failed on unknown_typed_by_cause.sio"; }
./bin/souc compile demos/year2_four_pillars/unknown_typed_by_cause.sio -o "${TMP}/unk_sio" > "${TMP}/unk.compile.log" 2>&1 \
  || { cat "${TMP}/unk.compile.log" >&2; gate_fail "souc compile failed on unknown_typed_by_cause.sio"; }
chmod +x "${TMP}/unk_sio"

"${CXX_BIN}" -std=c++23 -O2 -Wall -Wextra -Werror \
  tests/oracles/unknown_typed_by_cause/unknown_typed_by_cause_twin.cpp -o "${TMP}/unk_cpp" \
  || gate_fail "C++23 twin build failed"

"${TMP}/unk_sio" "${DATA}" > "${TMP}/sio.out" || { cat "${TMP}/sio.out" >&2; gate_fail "Sounio binary failed"; }
"${TMP}/unk_cpp" "${DATA}" > "${TMP}/cpp.out" || { cat "${TMP}/cpp.out" >&2; gate_fail "C++23 twin failed"; }
cmp "${TMP}/sio.out" "${TMP}/cpp.out" || {
  diff -u "${TMP}/cpp.out" "${TMP}/sio.out" >&2 || true
  gate_fail "Sounio vs C++23 receipt mismatch"
}
cat "${TMP}/sio.out"
grep -q '^qnan51_vectors	54	mismatches	0$' "${TMP}/sio.out" || gate_fail "qNaN51 mismatch"
grep -q '^manski_contains_true	1$' "${TMP}/sio.out" || gate_fail "Manski bound failed to cover truth"
python3 - "${TMP}/sio.out" <<'PY' || gate_fail "Manski decimal bounds are not outward-rounded enclosures of exact rationals"
from decimal import Decimal
from fractions import Fraction
import sys

kv = {}
for line in open(sys.argv[1]):
    parts = line.rstrip("\n").split("\t")
    if len(parts) == 2:
        kv[parts[0]] = parts[1]

lo_dec = Fraction(Decimal(kv["manski_lo"]))
hi_dec = Fraction(Decimal(kv["manski_hi"]))
lo_ex = Fraction(kv["manski_lo_exact"])
hi_ex = Fraction(kv["manski_hi_exact"])
if not (lo_dec <= lo_ex and hi_dec >= hi_ex):
    print(f"lo={lo_dec} exact_lo={lo_ex} hi={hi_dec} exact_hi={hi_ex}", file=sys.stderr)
    sys.exit(1)
PY
grep -q '^rung3_roundtrip_ok	303$' "${TMP}/sio.out" || gate_fail "Rung-3 round-trip incomplete"

echo "UNKNOWN_TYPED_BY_CAUSE_GATE_OK"
gate_pass "unknown_typed_by_cause_gate"
