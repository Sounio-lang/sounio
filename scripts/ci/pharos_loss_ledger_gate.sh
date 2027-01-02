#!/usr/bin/env bash
# Pillar I Gate (Year-2): Pharos Executable Loss Ledger, Closed-World IR Census,
# Precision-Demotion Dominance, Calibrated Crime Localization, and Sounio/C++23 Parity.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "pharos_loss_ledger_gate"

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_NV2_HANDLE_LOG2 MADAROS_STACK_KB || true

[[ -x "${REPO_ROOT}/bin/souc" ]] || gate_fail "bin/souc not executable"
CXX_BIN="${CXX:-g++}"
command -v "${CXX_BIN}" >/dev/null 2>&1 || gate_fail "C++ compiler not found: ${CXX_BIN}"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

./bin/souc check tools/pharos/pharos_ledger.sio > "${TMP}/ledger.check.log" 2>&1 \
  || { cat "${TMP}/ledger.check.log" >&2; gate_fail "souc check failed on tools/pharos/pharos_ledger.sio"; }
./bin/souc compile tools/pharos/pharos_ledger.sio -o "${TMP}/pharos_sio" > "${TMP}/ledger.compile.log" 2>&1 \
  || { cat "${TMP}/ledger.compile.log" >&2; gate_fail "souc compile failed on tools/pharos/pharos_ledger.sio"; }
chmod +x "${TMP}/pharos_sio"

"${CXX_BIN}" -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/pharos/pharos_ledger_twin.cpp -o "${TMP}/pharos_cpp" \
  || gate_fail "C++23 twin build failed"

./bin/souc check demos/year2_four_pillars/pharos_calibrated_crime.sio > "${TMP}/crime.check.log" 2>&1 \
  || { cat "${TMP}/crime.check.log" >&2; gate_fail "souc check failed on pharos_calibrated_crime.sio"; }
./bin/souc compile demos/year2_four_pillars/pharos_calibrated_crime.sio -o "${TMP}/crime_sio" > "${TMP}/crime.compile.log" 2>&1 \
  || { cat "${TMP}/crime.compile.log" >&2; gate_fail "souc compile failed on pharos_calibrated_crime.sio"; }
chmod +x "${TMP}/crime_sio"

# 1. Closed-world census of live self-hosted/ir/*.sio (50/50)
git -c core.preloadIndex=false ls-files 'self-hosted/ir/*.sio' | sort > "${TMP}/ir_files.txt"
ir_count="$(wc -l < "${TMP}/ir_files.txt" | tr -d ' ')"
[[ "${ir_count}" -ge 50 ]] || gate_fail "unexpectedly few IR files: ${ir_count}"

"${TMP}/pharos_sio" census "${TMP}/ir_files.txt" > "${TMP}/census.sio.out" \
  || { cat "${TMP}/census.sio.out" >&2; gate_fail "pharos_sio census refused live IR list"; }
"${TMP}/pharos_cpp" census "${TMP}/ir_files.txt" > "${TMP}/census.cpp.out" \
  || { cat "${TMP}/census.cpp.out" >&2; gate_fail "pharos_cpp census refused live IR list"; }
cmp "${TMP}/census.sio.out" "${TMP}/census.cpp.out" || gate_fail "census output mismatch Sounio vs C++23"
grep -q "PHAROS_CENSUS	OK	total=${ir_count}	registered=51	unaccounted=0" "${TMP}/census.sio.out" \
  || { cat "${TMP}/census.sio.out" >&2; gate_fail "live IR census not clean"; }

# Verify 51-module merge-commit parity including self-hosted/ir/soir_v6_module.sio on origin/main
{ cat "${TMP}/ir_files.txt"; printf 'self-hosted/ir/soir_v6_module.sio\n'; } | sort -u > "${TMP}/ir_merge51.txt"
"${TMP}/pharos_sio" census "${TMP}/ir_merge51.txt" > "${TMP}/census51.sio.out" \
  || { cat "${TMP}/census51.sio.out" >&2; gate_fail "pharos_sio census refused 51-module merge IR list"; }
"${TMP}/pharos_cpp" census "${TMP}/ir_merge51.txt" > "${TMP}/census51.cpp.out" \
  || { cat "${TMP}/census51.cpp.out" >&2; gate_fail "pharos_cpp census refused 51-module merge IR list"; }
cmp "${TMP}/census51.sio.out" "${TMP}/census51.cpp.out" || gate_fail "51-module census mismatch Sounio vs C++23"
grep -q "PHAROS_CENSUS	OK	total=51	registered=51	unaccounted=0" "${TMP}/census51.sio.out" \
  || { cat "${TMP}/census51.sio.out" >&2; gate_fail "51-module merge IR census not clean"; }

# Negative control: synthetic rogue unaccounted pass MUST fail with exit 2 (REFUSED_SILENCE)
cp "${TMP}/ir_files.txt" "${TMP}/ir_rogue.txt"
printf 'self-hosted/ir/rogue_unaccounted_pass.sio\n' >> "${TMP}/ir_rogue.txt"
rc_sio=0; "${TMP}/pharos_sio" census "${TMP}/ir_rogue.txt" > "${TMP}/rogue.sio.out" || rc_sio=$?
rc_cpp=0; "${TMP}/pharos_cpp" census "${TMP}/ir_rogue.txt" > "${TMP}/rogue.cpp.out" || rc_cpp=$?
[[ "${rc_sio}" -eq 2 && "${rc_cpp}" -eq 2 ]] || gate_fail "expected rc=2 for rogue pass (sio=${rc_sio}, cpp=${rc_cpp})"
cmp "${TMP}/rogue.sio.out" "${TMP}/rogue.cpp.out" || gate_fail "rogue census output mismatch"

ELF_SHA="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

# 2. Clean LossFree trace under --max-loss=loss-free -> ADMITTED (rc=0)
cat > "${TMP}/clean.tsv" <<'EOF'
self-hosted/ir/optimize.sio	100	loss-free	53
self-hosted/ir/dce.sio	101	loss-free	53
self-hosted/ir/inline.sio	102	loss-free	53
self-hosted/ir/numeric_payload.sio	103	loss-free	53
EOF
"${TMP}/pharos_sio" verify "${TMP}/clean.tsv" loss-free "${ELF_SHA}" > "${TMP}/clean.sio.cert"
"${TMP}/pharos_cpp" verify "${TMP}/clean.tsv" loss-free "${ELF_SHA}" > "${TMP}/clean.cpp.cert"
cmp "${TMP}/clean.sio.cert" "${TMP}/clean.cpp.cert" || gate_fail "clean cert mismatch Sounio vs C++23"
grep -q '^verdict	ADMITTED$' "${TMP}/clean.sio.cert" || gate_fail "clean trace not ADMITTED"

# 3. Calibrated crime: plant EXACTLY ONE reassociation at index 2 (site 202)
cat > "${TMP}/planted.tsv" <<'EOF'
self-hosted/ir/optimize.sio	100	loss-free	53
self-hosted/ir/dce.sio	101	loss-free	53
self-hosted/ir/egraph.sio	202	reassociation	53
self-hosted/ir/numeric_payload.sio	103	loss-free	53
EOF
rc_sio=0; "${TMP}/pharos_sio" verify "${TMP}/planted.tsv" rounding-shift "${ELF_SHA}" > "${TMP}/planted.sio.cert" || rc_sio=$?
rc_cpp=0; "${TMP}/pharos_cpp" verify "${TMP}/planted.tsv" rounding-shift "${ELF_SHA}" > "${TMP}/planted.cpp.cert" || rc_cpp=$?
[[ "${rc_sio}" -eq 1 && "${rc_cpp}" -eq 1 ]] || gate_fail "expected rc=1 for planted reassociation (sio=${rc_sio}, cpp=${rc_cpp})"
cmp "${TMP}/planted.sio.cert" "${TMP}/planted.cpp.cert" || gate_fail "planted cert mismatch Sounio vs C++23"
grep -q '^breach_index	2$' "${TMP}/planted.sio.cert" || gate_fail "planted breach_index != 2"
grep -q '^verdict	REFUSED_BUDGET$' "${TMP}/planted.sio.cert" || gate_fail "planted trace not REFUSED_BUDGET"

# Diff must catch ONLY index 2 (missed=0, hallucinated=0)
rc_sio=0; "${TMP}/pharos_sio" diff "${TMP}/clean.tsv" "${TMP}/planted.tsv" > "${TMP}/diff.sio.out" || rc_sio=$?
rc_cpp=0; "${TMP}/pharos_cpp" diff "${TMP}/clean.tsv" "${TMP}/planted.tsv" > "${TMP}/diff.cpp.out" || rc_cpp=$?
[[ "${rc_sio}" -eq 1 && "${rc_cpp}" -eq 1 ]] || gate_fail "expected rc=1 for non-empty diff"
cmp "${TMP}/diff.sio.out" "${TMP}/diff.cpp.out" || gate_fail "diff output mismatch Sounio vs C++23"
grep -q 'DIFF	index=2	site=202	pass=self-hosted/ir/egraph.sio	clean=loss-free	planted=reassociation' "${TMP}/diff.sio.out" \
  || { cat "${TMP}/diff.sio.out" >&2; gate_fail "diff missed planted site 202"; }
grep -q '^PHAROS_DIFF_COUNT	1$' "${TMP}/diff.sio.out" || gate_fail "diff hallucinated extra sites"

# 4. Ceiling breach / unregistered pass inside trace -> REFUSED_SILENCE (rc=2)
cat > "${TMP}/silence.tsv" <<'EOF'
self-hosted/ir/optimize.sio	100	loss-free	53
self-hosted/ir/dce.sio	999	reassociation	53
EOF
rc_sio=0; "${TMP}/pharos_sio" verify "${TMP}/silence.tsv" reassociation "${ELF_SHA}" > "${TMP}/silence.sio.cert" || rc_sio=$?
rc_cpp=0; "${TMP}/pharos_cpp" verify "${TMP}/silence.tsv" reassociation "${ELF_SHA}" > "${TMP}/silence.cpp.cert" || rc_cpp=$?
[[ "${rc_sio}" -eq 2 && "${rc_cpp}" -eq 2 ]] || gate_fail "expected rc=2 for ceiling-violating pass"
cmp "${TMP}/silence.sio.cert" "${TMP}/silence.cpp.cert" || gate_fail "silence cert mismatch Sounio vs C++23"
grep -q '^verdict	REFUSED_SILENCE$' "${TMP}/silence.sio.cert" || gate_fail "ceiling breach not REFUSED_SILENCE"

# 4b. Missing-file, directory-path (rc=3), and genuinely empty 0-byte file (rc=0) parity
MISSING="${TMP}/does_not_exist.tsv"
: > "${TMP}/empty.tsv"

for cmd_name in census verify diff_a diff_b; do
  case "${cmd_name}" in
    census)
      rc_sio=0; "${TMP}/pharos_sio" census "${MISSING}" >/dev/null 2>&1 || rc_sio=$?
      rc_cpp=0; "${TMP}/pharos_cpp" census "${MISSING}" >/dev/null 2>&1 || rc_cpp=$?
      ;;
    verify)
      rc_sio=0; "${TMP}/pharos_sio" verify "${MISSING}" loss-free "${ELF_SHA}" >/dev/null 2>&1 || rc_sio=$?
      rc_cpp=0; "${TMP}/pharos_cpp" verify "${MISSING}" loss-free "${ELF_SHA}" >/dev/null 2>&1 || rc_cpp=$?
      ;;
    diff_a)
      rc_sio=0; "${TMP}/pharos_sio" diff "${MISSING}" "${TMP}/clean.tsv" >/dev/null 2>&1 || rc_sio=$?
      rc_cpp=0; "${TMP}/pharos_cpp" diff "${MISSING}" "${TMP}/clean.tsv" >/dev/null 2>&1 || rc_cpp=$?
      ;;
    diff_b)
      rc_sio=0; "${TMP}/pharos_sio" diff "${TMP}/clean.tsv" "${MISSING}" >/dev/null 2>&1 || rc_sio=$?
      rc_cpp=0; "${TMP}/pharos_cpp" diff "${TMP}/clean.tsv" "${MISSING}" >/dev/null 2>&1 || rc_cpp=$?
      ;;
  esac
  [[ "${rc_sio}" -eq 3 && "${rc_cpp}" -eq 3 ]] || gate_fail "expected rc=3 for missing path on ${cmd_name} (sio=${rc_sio}, cpp=${rc_cpp})"
done

rc_sio=0; "${TMP}/pharos_sio" verify "${TMP}" loss-free "${ELF_SHA}" >/dev/null 2>&1 || rc_sio=$?
rc_cpp=0; "${TMP}/pharos_cpp" verify "${TMP}" loss-free "${ELF_SHA}" >/dev/null 2>&1 || rc_cpp=$?
[[ "${rc_sio}" -eq 3 && "${rc_cpp}" -eq 3 ]] || gate_fail "expected rc=3 for directory path (sio=${rc_sio}, cpp=${rc_cpp})"

rc_sio=0; "${TMP}/pharos_sio" verify "${TMP}/empty.tsv" loss-free "${ELF_SHA}" > "${TMP}/empty.sio.cert" || rc_sio=$?
rc_cpp=0; "${TMP}/pharos_cpp" verify "${TMP}/empty.tsv" loss-free "${ELF_SHA}" > "${TMP}/empty.cpp.cert" || rc_cpp=$?
[[ "${rc_sio}" -eq 0 && "${rc_cpp}" -eq 0 ]] || gate_fail "expected rc=0 for empty 0-byte trace (sio=${rc_sio}, cpp=${rc_cpp})"
cmp "${TMP}/empty.sio.cert" "${TMP}/empty.cpp.cert" || gate_fail "empty trace cert mismatch Sounio vs C++23"
grep -q '^verdict	ADMITTED$' "${TMP}/empty.sio.cert" || gate_fail "empty trace not ADMITTED"
grep -q '^pass_count	0$' "${TMP}/empty.sio.cert" || gate_fail "empty trace pass_count != 0"

# 5. Live algebraic + IEEE-754 + dominance witness execution
"${TMP}/crime_sio" > "${TMP}/crime.run.out" 2>&1 \
  || { cat "${TMP}/crime.run.out" >&2; gate_fail "pharos_calibrated_crime.sio failed at runtime"; }
grep -q "PHAROS_CALIBRATED_CRIME_WITNESS_PASS" "${TMP}/crime.run.out" \
  || { cat "${TMP}/crime.run.out" >&2; gate_fail "missing PHAROS_CALIBRATED_CRIME_WITNESS_PASS"; }

echo "PHAROS_LOSS_LEDGER_GATE_OK census=${ir_count}/51 planted_diff=1/1 cert_sha=$(grep '^cert_sha256' "${TMP}/planted.sio.cert" | cut -f2)"
gate_pass "pharos_loss_ledger_gate"
