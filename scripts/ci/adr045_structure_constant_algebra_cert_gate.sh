#!/usr/bin/env bash
# ADR-045 Gate: Certified Algebraic Laws from Structure Constants, Constructive
# Fano Decidability, Polarized Alternativity/Flexibility & IEEE-754 ZD Safety
# (`E252` hardened, `E395..E398`, `certified_selective` e-graph saturation T91..T93).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr045_structure_constant_algebra_cert_gate"

REQUIRE_PASS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-pass) REQUIRE_PASS=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_NV2_HANDLE_LOG2 MADAROS_STACK_KB || true

if [[ -z "${MADAROS_RAW_BIN:-}" && -x "${REPO_ROOT}/artifacts/self-hosted/madaros" ]]; then
  export MADAROS_RAW_BIN="${REPO_ROOT}/artifacts/self-hosted/madaros"
fi

if [[ ! -x "${REPO_ROOT}/bin/souc" ]]; then
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then
    gate_fail "bin/souc not executable"
  fi
  gate_skip "bin/souc not executable"
fi

if [[ -z "${MADAROS_RAW_BIN:-}" && -z "${SOUNIO_MADAROS_BIN:-}" && ! -x "${REPO_ROOT}/bin/madaros-linux-x86_64" && ! -x "${REPO_ROOT}/artifacts/self-hosted/madaros" ]]; then
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then
    gate_fail "no Madaros compiler binary available (--require-pass set)"
  fi
  gate_skip "no Madaros compiler binary available"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

NEG_CASES=(
  "tests/compile-fail/adr045_e252_fano_selective_dim16_sc.sio|E252"
  "tests/compile-fail/adr045_e395_false_commutativity_quaternion.sio|E395"
  "tests/compile-fail/adr045_e395_false_associativity_octonion.sio|E395"
  "tests/compile-fail/adr045_e396_sedenion_basis_square_trap.sio|E396"
  "tests/compile-fail/adr045_e397_unbacked_certified_selective.sio|E397"
  "tests/compile-fail/adr045_e398_float_zero_zd_collapse_nan.sio|E398"
)

neg_count=0
for spec in "${NEG_CASES[@]}"; do
  src="${spec%%|*}"
  code="${spec##*|}"
  [[ -r "${src}" ]] || gate_fail "missing compile-fail fixture: ${src}"
  base="$(basename "${src}" .sio)"

  log_chk="${TMP}/${base}.check.log"
  sounio_capture_rc RC_CHK "${log_chk}" -- ./bin/souc check "${src}"
  sounio_expect_refusal "${RC_CHK}" "${log_chk}" "${code}" \
    || gate_fail "expected ${code} refusal from souc check on ${src} (rc=${RC_CHK}, $(sounio_refusal_reason))"

  neg_elf="${TMP}/${base}.elf"
  log_cmp="${TMP}/${base}.compile.log"
  sounio_capture_rc RC_CMP "${log_cmp}" -- ./bin/souc compile "${src}" -o "${neg_elf}"
  sounio_expect_failed_exit "${RC_CMP}" "${log_cmp}" \
    || gate_fail "expected failed exit from souc compile on ${src} (rc=${RC_CMP})"
  [[ -s "${neg_elf}" ]] && gate_fail "failed structure-constant contract left ELF binary behind: ${neg_elf}"

  neg_count=$((neg_count + 1))
done
[[ "${neg_count}" -eq 6 ]] || gate_fail "expected 6 negative ADR-045 fixtures, ran ${neg_count}"
echo "ADR045_NEG_PASS count=${neg_count}"

# Positive runtime witness: structure_cert.sio + certified_selective Sedenion + Sedenion census
pos_elf="${TMP}/adr045_sc_cert.elf"
./bin/souc compile tests/run-pass/adr045_structure_constant_cert_and_sedenion_census.sio -o "${pos_elf}" > "${TMP}/pos_compile.log" 2>&1 \
  || { cat "${TMP}/pos_compile.log" >&2; gate_fail "failed to compile adr045_structure_constant_cert_and_sedenion_census.sio"; }
chmod +x "${pos_elf}"
"${pos_elf}" > "${TMP}/pos_exec.log" 2>&1 \
  || { cat "${TMP}/pos_exec.log" >&2; gate_fail "adr045_sc_cert.elf failed"; }
grep -q "ADR045_SC_CERT_PASS non_assoc=0,168,1848 pol_alt_fail=672 zd_pairs=336" "${TMP}/pos_exec.log" \
  || { cat "${TMP}/pos_exec.log" >&2; gate_fail "missing expected ADR045_SC_CERT_PASS output marker"; }

# Live E-Graph certified_selective saturation tests (T143i..T143k in Madaros --self-test)
MADAROS_SELFTEST_BIN="${MADAROS_RAW_BIN:-${SOUNIO_MADAROS_BIN:-${REPO_ROOT}/bin/madaros-linux-x86_64}}"
[[ -x "${MADAROS_SELFTEST_BIN}" ]] || gate_fail "no executable Madaros binary for --self-test: ${MADAROS_SELFTEST_BIN}"
timeout 60 "${MADAROS_SELFTEST_BIN}" --self-test > "${TMP}/eg_selftest.log" 2>&1 || true
[[ -s "${TMP}/eg_selftest.log" ]] || gate_fail "madaros --self-test produced empty output"
for tid in T143i T143j T143k; do
  grep -q "${tid} OK" "${TMP}/eg_selftest.log" \
    || { tail -n 40 "${TMP}/eg_selftest.log" >&2; gate_fail "missing ${tid} OK in madaros --self-test"; }
  if grep -q "FAIL: ${tid}" "${TMP}/eg_selftest.log"; then
    tail -n 40 "${TMP}/eg_selftest.log" >&2
    gate_fail "reported FAIL: ${tid} in madaros --self-test"
  fi
done

# CPU reference sweep for Cayley-Dickson tensor & 65536 IEEE-754 ZD parity
python3 benchmarks/gpu/adr045_cayley_dickson_structure_cert_gpu.py --cpu-only > "${TMP}/gpu_cpu_ref.log" 2>&1 \
  || { cat "${TMP}/gpu_cpu_ref.log" >&2; gate_fail "ADR-045 CPU reference oracle failed"; }
grep -q "ADR045_GPU_CPU_ORACLE_PASS" "${TMP}/gpu_cpu_ref.log" \
  || { cat "${TMP}/gpu_cpu_ref.log" >&2; gate_fail "missing ADR045_GPU_CPU_ORACLE_PASS"; }

gate_pass "ADR-045 Structure-Constant Algebra Cert passed (${neg_count} E252/E395-E398 refusals + runtime census + live T143i-k + CPU oracle)"
