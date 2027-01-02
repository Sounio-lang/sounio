#!/usr/bin/env bash
# Pharos Live umbrella gate: runs every gate of the live loss ledger against
# one compiler built from this source tree.
#
#   1. route census         the table of passes still matches the source
#   2. ledger self-tests    the ledger core, built and run by the compiler
#   3. differential control the comparison can see a one-ulp difference
#   4. differential         -O against no -O on the corpus, conditioned on the
#                           ledger, plus the positive control (a real lossy
#                           rewrite must be reported, also when its reporter
#                           is silenced)
#   5. events               every optimiser pass is bracketed and noted
#   6. emission             the sidecar, its binding to the ELF, cache bypass
#   7. refusal              --max-loss and E448
#   8. verifier             real ledgers accepted by two independent checkers,
#                           tampered ones refused
#   9. unchanged bytes      with no ledger flag the ELF equals the base
#                           compiler's (needs --base)
#
# Usage:
#   bash scripts/ci/sounio_pharos_live_gate.sh --madaros PATH [--base PATH]
#
# --madaros is a raw Madaros binary built from THIS tree. A prebuilt binary
# that predates the ledger silently ignores --emit-loss-ledger; gates 4 to 8
# detect that and fail. Gate 9 needs a second compiler built from the base
# revision; without --base it is reported as not run, in the final line, and
# never counted as passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "sounio_pharos_live_gate"

MADAROS=""
BASE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --madaros) MADAROS="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done
[[ -n "${MADAROS}" && -x "${MADAROS}" ]] || gate_fail "no Madaros raw binary (pass --madaros PATH, built from this tree)"
if [[ -n "${BASE}" ]]; then
  [[ -x "${BASE}" ]] || gate_fail "--base ${BASE} is not an executable"
fi

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
ulimit -S -s unlimited 2>/dev/null || true

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

passed=0
# run_gate NAME OK_MARKER COMMAND...  -- the gate must exit 0 AND print its marker.
run_gate() {
  local name="$1" marker="$2"; shift 2
  local log="${TMP}/${name}.log"
  local rc=0
  "$@" >"${log}" 2>&1 || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    tail -25 "${log}" >&2
    gate_fail "${name} failed (exit ${rc})"
  fi
  local line
  line="$(grep -F "${marker}" "${log}" | tail -n1 || true)"
  [[ -n "${line}" ]] || { tail -25 "${log}" >&2; gate_fail "${name} exited 0 without printing ${marker}"; }
  echo "  ${line}"
  passed=$((passed + 1))
}

run_gate census "PHAROS_ROUTE_CENSUS_GATE_OK table=" \
  bash scripts/ci/pharos_route_census_gate.sh

# The ledger core's self-tests are a program; build it with the compiler under test.
self_test() {
  "${MADAROS}" build self-hosted/ir/loss_ledger_self_test_runner.sio --target native -o "${TMP}/ll_selftest" \
    >"${TMP}/ll_selftest.build.log" 2>&1 || { tail -20 "${TMP}/ll_selftest.build.log"; return 1; }
  [[ -s "${TMP}/ll_selftest" ]] || { echo "no self-test ELF produced"; return 1; }
  chmod +x "${TMP}/ll_selftest"
  "${TMP}/ll_selftest"
}
run_gate ledger_self_tests "loss_ledger_self_test: ALL PASS" self_test

run_gate differential_control "PHAROS_LIVE_DIFFERENTIAL_SELF_TEST_OK" \
  bash scripts/ci/pharos_live_differential_gate.sh --self-test --madaros "${MADAROS}"
run_gate differential "PHAROS_LIVE_DIFFERENTIAL_GATE_OK programs=" \
  bash scripts/ci/pharos_live_differential_gate.sh --madaros "${MADAROS}" --research-center
grep -F "POSITIVE_CONTROL " "${TMP}/differential.log" | tail -n1 | sed 's/^/  /' \
  || gate_fail "the differential gate printed no POSITIVE_CONTROL line"
grep -q "positive_control=1" "${TMP}/differential.log" || gate_fail "the positive control did not run"

run_gate events "PHAROS_LIVE_EVENTS_GATE_OK programs=" \
  bash scripts/ci/pharos_live_events_gate.sh --madaros "${MADAROS}"
run_gate emission "PHAROS_LIVE_EMISSION_GATE_OK ledgers=" \
  bash scripts/ci/pharos_live_emission_gate.sh --madaros "${MADAROS}"
run_gate refusal "PHAROS_LIVE_REFUSAL_GATE_OK code=" \
  bash scripts/ci/pharos_live_refusal_gate.sh --madaros "${MADAROS}"
run_gate verifier "PHAROS_LOSS_LEDGER_GATE_OK ledgers=" \
  bash scripts/ci/pharos_loss_ledger_gate.sh --madaros "${MADAROS}"

unchanged="not-run"
if [[ -n "${BASE}" ]]; then
  run_gate unchanged_bytes "PHAROS_LIVE_UNCHANGED_BYTES_GATE_OK programs=" \
    bash scripts/ci/pharos_live_unchanged_bytes_gate.sh --base "${BASE}" --new "${MADAROS}"
  unchanged="run"
else
  echo "  UNCHANGED_BYTES_NOT_RUN no --base compiler was given; this claim is not checked by this run"
fi

echo "SOUNIO_PHAROS_LIVE_GATE_OK gates_passed=${passed} unchanged_bytes=${unchanged}"
gate_pass "sounio_pharos_live_gate"
