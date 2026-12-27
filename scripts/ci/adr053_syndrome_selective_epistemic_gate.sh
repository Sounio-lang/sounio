#!/usr/bin/env bash
# ADR-053 Gate: Hardware-Syndrome Selective Epistemic Conditioning (alpha + gamma + Silicon, E441..E445)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "adr053_syndrome_selective_epistemic_gate"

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
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then gate_fail "bin/souc not executable"; fi
  gate_skip "bin/souc not executable"
fi

if [[ -z "${MADAROS_RAW_BIN:-}" && -z "${SOUNIO_MADAROS_BIN:-}" && ! -x "${REPO_ROOT}/bin/madaros-linux-x86_64" && ! -x "${REPO_ROOT}/artifacts/self-hosted/madaros" ]]; then
  if [[ "${REQUIRE_PASS}" -eq 1 ]]; then gate_fail "no Madaros compiler binary available (--require-pass set)"; fi
  gate_skip "no Madaros compiler binary available"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

NEG_CASES=(
  "tests/compile-fail/adr053_e441_unconditioned_seu_fusion.sio|E441"
  "tests/compile-fail/adr053_e442_hardware_censoring_bias.sio|E442"
  "tests/compile-fail/adr053_e443_split_brain_extraction.sio|E443"
  "tests/compile-fail/adr053_e444_unsynced_spatial_merge.sio|E444"
  "tests/compile-fail/adr053_e445_reference_is_lane.sio|E445"
  "tests/compile-fail/adr053_e445_repeated_lane.sio|E445"
  "tests/compile-fail/adr053_e445_unconditioned.sio|E445"
  "tests/compile-fail/adr053_e445_wrong_vote.sio|E445"
  "tests/compile-fail/adr053_e445_bare_exact.sio|E445"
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
  [[ -s "${neg_elf}" ]] && gate_fail "failed ADR-053 contract left ELF binary behind: ${neg_elf}"

  neg_count=$((neg_count + 1))
done
echo "ADR053_NEG_PASS count=${neg_count}"

pos_src="tests/run-pass/adr053_syndrome_selective_epistemic_pbpk.sio"
[[ -r "${pos_src}" ]] || gate_fail "missing positive witness: ${pos_src}"
pos_elf="${TMP}/adr053_syndrome_selective_epistemic_pbpk.elf"
./bin/souc compile "${pos_src}" -o "${pos_elf}" > "${TMP}/pos_compile.log" 2>&1 \
  || { cat "${TMP}/pos_compile.log" >&2; gate_fail "failed to compile ${pos_src}"; }
chmod +x "${pos_elf}"
"${pos_elf}" > "${TMP}/pos_run.log" 2>&1 \
  || { cat "${TMP}/pos_run.log" >&2; gate_fail "${pos_src} failed at runtime"; }
grep -q "ADR053_SYNDROME_SELECTIVE_EPISTEMIC_PASS" "${TMP}/pos_run.log" \
  || { cat "${TMP}/pos_run.log" >&2; gate_fail "missing ADR053_SYNDROME_SELECTIVE_EPISTEMIC_PASS"; }

exact_src="tests/run-pass/adr053_exact_evidence.sio"
./bin/souc compile "$exact_src" -o "$TMP/exact" > "$TMP/exact_compile.log" 2>&1 \
  || { cat "$TMP/exact_compile.log" >&2; gate_fail "failed to compile $exact_src"; }
chmod +x "$TMP/exact"
"$TMP/exact" > "$TMP/exact_run.log" 2>&1 \
  || { rc=$?; cat "$TMP/exact_run.log" >&2; gate_fail "exactness witness failed (rc=$rc)"; }
grep -q ADR053_EXACT_EVIDENCE_PASS "$TMP/exact_run.log" || gate_fail "missing exactness witness"
echo "ADR053_POS_PASS"
gate_pass "adr053_syndrome_selective_epistemic_gate"
