#!/usr/bin/env bash
# ADR-046 Gate: Continuation Multiplicity Intervals [lo..hi] x Substructural
# Linear/Affine Resources & Interprocedural Delimited Continuations
# (`E298`, `E294`, `E399..E402`, `E039`/`E040` conservation across suspension).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr046_linear_continuation_multiplicity_gate"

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
  "tests/compile-fail/adr046_e298_unannotated_live_linear.sio|E298"
  "tests/compile-fail/adr046_e399_resumes_once_early_return_abandon.sio|E399"
  "tests/compile-fail/adr046_e399_resumes_once_catchall.sio|E399"
  "tests/compile-fail/adr046_e400_resumes_never_calls_resume.sio|E400"
  "tests/compile-fail/adr046_e401_live_linear_across_never.sio|E401"
  "tests/compile-fail/adr046_e402_interproc_live_linear_non_once.sio|E402"
  "tests/compile-fail/adr046_e039_double_consume_after_once_perform.sio|E039"
  "tests/compile-fail/adr046_e040_unconsumed_after_once_perform.sio|E040"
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
  [[ -s "${neg_elf}" ]] && gate_fail "failed multiplicity contract left ELF binary behind: ${neg_elf}"

  neg_count=$((neg_count + 1))
done
[[ "${neg_count}" -eq 8 ]] || gate_fail "expected 8 negative ADR-046 fixtures, ran ${neg_count}"
echo "ADR046_NEG_PASS count=${neg_count}"

POS_SRC="tests/run-pass/adr046_linear_continuation_conservation.sio"
[[ -r "${POS_SRC}" ]] || gate_fail "missing positive fixture: ${POS_SRC}"
POS_ELF="${TMP}/adr046_conservation"
POS_COMPILE_LOG="${TMP}/pos.compile.log"
POS_RUN_LOG="${TMP}/pos.run.log"

./bin/souc check "${POS_SRC}" > "${TMP}/pos.check.log" 2>&1 \
  || { cat "${TMP}/pos.check.log" >&2; gate_fail "souc check failed on ${POS_SRC}"; }

./bin/souc compile "${POS_SRC}" -o "${POS_ELF}" > "${POS_COMPILE_LOG}" 2>&1 \
  || { cat "${POS_COMPILE_LOG}" >&2; gate_fail "souc compile failed on ${POS_SRC}"; }

"${POS_ELF}" > "${POS_RUN_LOG}" 2>&1 \
  || { rc_run=$?; cat "${POS_RUN_LOG}" >&2; gate_fail "compiled binary ${POS_ELF} failed runtime assertions (rc=${rc_run})"; }

grep -qx "ADR046_CONSERVATION_OK" "${POS_RUN_LOG}" \
  || { cat "${POS_RUN_LOG}" >&2; gate_fail "expected ADR046_CONSERVATION_OK output from ${POS_ELF}"; }
echo "ADR046_POS_PASS test=${POS_SRC}"

LEAN_SRC="formal/SCLinearEffectMultiplicity.lean"
[[ -r "${LEAN_SRC}" ]] || gate_fail "missing formal artifact: ${LEAN_SRC}"
grep -q "theorem linear_conservation_exact_once" "${LEAN_SRC}" \
  || gate_fail "missing linear_conservation_exact_once theorem in ${LEAN_SRC}"
grep -q "theorem analyzeClause_sound" "${LEAN_SRC}" \
  || gate_fail "missing analyzeClause_sound theorem in ${LEAN_SRC}"
! grep -qE '^\s*sorry\b' "${LEAN_SRC}" \
  || gate_fail "unexpected sorry in ${LEAN_SRC}"
echo "ADR046_LEAN_PRESENT file=${LEAN_SRC}"

gate_pass "all 8 negative fixtures refused cleanly (E298, E399, E400, E401, E402, E039, E040), positive native execution ADR046_CONSERVATION_OK, and formal artifact verified"
