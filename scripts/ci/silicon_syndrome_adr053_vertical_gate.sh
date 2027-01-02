#!/usr/bin/env bash
# Pillar IV Gate (Year-2):
#   1. Compile demos/year2_four_pillars/silicon_syndrome_clinical_krnl.sio TWO ways:
#        - native x86-64 ELF (`./bin/souc compile`)
#        - Alveo U250 HLS C++ + standalone Lean 4 certificate (`./bin/madaros build -t fpga-u250 --emit-lean-cert`)
#   2. Verify emitted Lean 4 certificate contains zero axiom/sorry/native_decide/Lean.ofReduceBool
#      and passes pure-kernel `lake env lean` check (ADR-050).
#   3. Compile & run demos/year2_four_pillars/silicon_syndrome_adr053_cohort.sio on UCI Cleveland (N=303)
#      and compare byte-for-byte against C++23 oracle linked directly to the Madaros-emitted HLS C++ kernel!
#   4. Re-verify ADR-049 E420 and ADR-053 E441..E445 refusal contracts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "silicon_syndrome_adr053_vertical_gate"

SKIP_LEAN_IF_MISSING=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-lean-kernel-if-unavailable) SKIP_LEAN_IF_MISSING=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_NV2_HANDLE_LOG2 MADAROS_STACK_KB || true

[[ -x "${REPO_ROOT}/bin/souc" ]] || gate_fail "bin/souc not executable"
[[ -x "${REPO_ROOT}/bin/madaros" ]] || gate_fail "bin/madaros not executable"
CXX_BIN="${CXX:-g++}"
command -v "${CXX_BIN}" >/dev/null 2>&1 || gate_fail "C++ compiler not found: ${CXX_BIN}"
DATA="datasets/san_real_patient/processed.cleveland.data"
[[ -r "${DATA}" ]] || gate_fail "missing dataset: ${DATA}"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# 1. Dual compile of clinical Kulisch136 TMR kernel (native ELF + U250 HLS C++ + Lean cert)
KRNL="demos/year2_four_pillars/silicon_syndrome_clinical_krnl.sio"
./bin/souc compile "${KRNL}" -o "${TMP}/krnl.elf" > "${TMP}/krnl.elf.log" 2>&1 \
  || { cat "${TMP}/krnl.elf.log" >&2; gate_fail "native compile failed on ${KRNL}"; }
chmod +x "${TMP}/krnl.elf"
"${TMP}/krnl.elf" > "${TMP}/krnl.run.log" 2>&1 \
  || { cat "${TMP}/krnl.run.log" >&2; gate_fail "native kernel selftest failed"; }
grep -q "YEAR2_CLINICAL_KULISCH136_KRNL_SELFTEST_PASS" "${TMP}/krnl.run.log" \
  || gate_fail "missing YEAR2_CLINICAL_KULISCH136_KRNL_SELFTEST_PASS"

KRNL_CPP="${TMP}/krnl_year2.cpp"
KRNL_CERT="${TMP}/krnl_year2_cert.lean"
./bin/madaros build "${KRNL}" -t fpga-u250 -o "${KRNL_CPP}" --emit-lean-cert "${KRNL_CERT}" > "${TMP}/krnl.hls.log" 2>&1 \
  || { cat "${TMP}/krnl.hls.log" >&2; gate_fail "madaros build -t fpga-u250 --emit-lean-cert failed"; }
grep -q "SIO_FPGA_EMIT_OK" "${TMP}/krnl.hls.log" || gate_fail "missing SIO_FPGA_EMIT_OK"
grep -q "SIO_LEAN_CERT_OK" "${TMP}/krnl.hls.log" || gate_fail "missing SIO_LEAN_CERT_OK"
grep -q "bank\[4\]\[8\]\[18\]" "${KRNL_CPP}" || gate_fail "HLS C++ missing 4x8 LUTRAM bank[4][8][18]"
grep -q "kulisch136_tmr_vote_syndrome" "${KRNL_CPP}" || gate_fail "HLS C++ missing TMR voter"

# 2. Pure-kernel Lean 4 certificate audit
[[ -s "${KRNL_CERT}" ]] || gate_fail "missing Lean certificate ${KRNL_CERT}"
if grep -vF 'Zero custom axioms, zero sorry, zero native_decide.' "${KRNL_CERT}" | grep -qE '\b(axiom|sorry|native_decide|Lean\.ofReduceBool)\b'; then
  cat "${KRNL_CERT}" >&2
  gate_fail "Lean certificate contains forbidden axiom/sorry/native_decide!"
fi
if [[ -d "${HOME}/.elan/bin" ]]; then export PATH="${HOME}/.elan/bin:${PATH}"; fi
if command -v lake >/dev/null 2>&1; then
  (cd formal && LEAN_NUM_THREADS=1 lake env lean "${KRNL_CERT}") > "${TMP}/cert.lean.log" 2>&1 \
    || { cat "${TMP}/cert.lean.log" >&2; gate_fail "pure-kernel lake env lean rejected ${KRNL_CERT}"; }
  echo "YEAR2_LEAN_CERT_KERNEL_VERIFIED sha256=$(sha256sum "${KRNL_CERT}" | cut -d' ' -f1)"
elif [[ "${SKIP_LEAN_IF_MISSING}" -eq 1 ]]; then
  echo "YEAR2_LEAN_CERT_KERNEL_SKIPPED (lake unavailable)"
else
  gate_fail "lake not found for pure-kernel certificate verification"
fi

# 3. Native Sounio ADR-053 N=303 cohort vs C++23 oracle linked directly to emitted HLS C++ kernel!
COHORT="demos/year2_four_pillars/silicon_syndrome_adr053_cohort.sio"
./bin/souc compile "${COHORT}" -o "${TMP}/cohort_sio" > "${TMP}/cohort.compile.log" 2>&1 \
  || { cat "${TMP}/cohort.compile.log" >&2; gate_fail "native compile failed on ${COHORT}"; }
chmod +x "${TMP}/cohort_sio"

"${CXX_BIN}" -std=c++23 -O2 -Wall -Wextra -Werror \
  "${KRNL_CPP}" tests/oracles/silicon_syndrome/silicon_syndrome_cohort_twin.cpp -o "${TMP}/cohort_hls_cpp" \
  || gate_fail "failed linking C++23 twin against Madaros-emitted HLS kernel"

"${TMP}/cohort_sio" "${DATA}" > "${TMP}/sio.out" || { cat "${TMP}/sio.out" >&2; gate_fail "cohort_sio failed"; }
"${TMP}/cohort_hls_cpp" "${DATA}" > "${TMP}/cpp.out" || { cat "${TMP}/cpp.out" >&2; gate_fail "cohort_hls_cpp failed"; }
cmp "${TMP}/sio.out" "${TMP}/cpp.out" || {
  diff -u "${TMP}/cpp.out" "${TMP}/sio.out" >&2 || true
  gate_fail "Sounio native vs emitted-HLS C++23 cohort receipt mismatch"
}
cat "${TMP}/sio.out"

# 4. E420 and E441..E445 refusal controls
sounio_capture_rc RC_E420 "${TMP}/e420.log" -- ./bin/madaros build tests/compile-fail/adr049_e420_lean_cert_without_contract.sio -o "${TMP}/e420.elf" --emit-lean-cert "${TMP}/e420.lean"
[[ "${RC_E420}" -ne 0 ]] || gate_fail "E420 was not refused"
grep -q "E420" "${TMP}/e420.log" || gate_fail "missing E420 code"
[[ ! -e "${TMP}/e420.lean" && ! -e "${TMP}/e420.elf" ]] || gate_fail "E420 left partial artifact"

for spec in \
  "tests/compile-fail/adr053_e441_unconditioned_seu_fusion.sio|E441" \
  "tests/compile-fail/adr053_e442_hardware_censoring_bias.sio|E442" \
  "tests/compile-fail/adr053_e443_split_brain_extraction.sio|E443" \
  "tests/compile-fail/adr053_e444_unsynced_spatial_merge.sio|E444" \
  "tests/compile-fail/adr053_e445_bare_exact.sio|E445"; do
  src="${spec%%|*}"
  code="${spec##*|}"
  base="$(basename "${src}" .sio)"
  sounio_capture_rc RC_NEG "${TMP}/${base}.log" -- ./bin/souc check "${src}"
  sounio_expect_refusal "${RC_NEG}" "${TMP}/${base}.log" "${code}" \
    || gate_fail "expected ${code} refusal on ${src} (rc=${RC_NEG})"
done

echo "SILICON_SYNDROME_ADR053_VERTICAL_GATE_OK"
gate_pass "silicon_syndrome_adr053_vertical_gate"
