#!/usr/bin/env bash
# Pillar I gate (Year-2), Pharos Live: the checker verifies ledgers the compiler
# wrote, bound to the ELF the compiler wrote.
#
# What it does:
#   1. builds tools/pharos/pharos_ledger.sio and its C++23 twin;
#   2. compiles three corpus programs with the raw Madaros binary, without -O
#      and with -O, each with --emit-loss-ledger;
#   3. verifies each ledger against its ELF with both executables and requires
#      exit 0 and byte-identical stdout;
#   4. tampers, each on a copy of a real ledger or ELF, and requires the same
#      exit code and the same stdout from both executables:
#        - one byte of the ELF flipped            -> exit 3 (rule 9)
#        - one event's grade edited upward        -> exit 3 (rule 5)
#        - the `stage 110` line deleted           -> exit 3 (rule 2)
#        - one stage rewritten to basis `none`,
#          with the verdict line kept consistent  -> exit 2
#        - the three `census` stages and the verdict
#          rewritten to `event` (basis swap)      -> exit 3 (rule 3)
#   5. over budget: the research fixture built with -O and
#      SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1, whose ledger must compose above
#      loss-free; verified under the budget `loss-free` -> exit 1, and under its
#      own grade -> exit 0.
#
# On the edited grade: it gives exit 3, not exit 1, and that is the right
# answer. A ledger with one grade raised no longer recomputes (its stage line
# and its verdict line still carry the old grade), and no pass that reports
# loss-free events (2..13) may report `reassociation`. Exit 1 means "a
# consistent ledger whose grade is above the budget", so it is shown in step 5
# on a ledger the compiler really wrote.
#
# On the basis swap: it needs no other edit to be self-consistent (the weakest
# basis of three `event` stages and an `event` optimizer is `event`), so only
# the rule that a stage carries the basis the compiler has for it refuses it.
# Without that rule a census could be turned into a measurement by editing text.
#
# There is no hand-written ledger and no placeholder digest in this gate: every
# ledger comes from a compilation, and every tamper starts from one.
#
# Usage:
#   bash scripts/ci/pharos_loss_ledger_gate.sh [--madaros PATH]
#
# PATH is a raw Madaros binary. bin/madaros cannot be used: it refuses -O
# (bin/madaros:682). Without --madaros the gate takes MADAROS_RAW_BIN,
# SOUNIO_MADAROS_BIN, artifacts/self-hosted/madaros, bin/madaros-linux-x86_64,
# in that order, which is the order bin/madaros uses.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "pharos_loss_ledger_gate"

MADAROS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --madaros) [[ $# -ge 2 ]] || gate_fail "--madaros needs a path"; MADAROS="$2"; shift 2 ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_NV2_HANDLE_LOG2 MADAROS_STACK_KB || true

[[ -x "${REPO_ROOT}/bin/souc" ]] || gate_fail "bin/souc not executable"
CXX_BIN="${CXX:-g++}"
command -v "${CXX_BIN}" >/dev/null 2>&1 || gate_fail "C++ compiler not found: ${CXX_BIN}"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# --- 1. The two checkers ------------------------------------------------------

./bin/souc check tools/pharos/pharos_ledger.sio > "${TMP}/ledger.check.log" 2>&1 \
  || { cat "${TMP}/ledger.check.log" >&2; gate_fail "souc check failed on tools/pharos/pharos_ledger.sio"; }
./bin/souc compile tools/pharos/pharos_ledger.sio -o "${TMP}/pharos_sio" > "${TMP}/ledger.compile.log" 2>&1 \
  || { cat "${TMP}/ledger.compile.log" >&2; gate_fail "souc compile failed on tools/pharos/pharos_ledger.sio"; }
chmod +x "${TMP}/pharos_sio"
require_elf "${TMP}/pharos_sio" "the Sounio checker did not compile to an ELF"

"${CXX_BIN}" -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/pharos/pharos_ledger_twin.cpp -o "${TMP}/pharos_cpp" \
  || gate_fail "C++23 twin build failed"

# The lattice witness of Pillar I (composition, dominance, IEEE-754 facts). It
# does not read a ledger; it is run here because no other gate runs it.
./bin/souc check demos/year2_four_pillars/pharos_calibrated_crime.sio > "${TMP}/crime.check.log" 2>&1 \
  || { cat "${TMP}/crime.check.log" >&2; gate_fail "souc check failed on pharos_calibrated_crime.sio"; }
./bin/souc compile demos/year2_four_pillars/pharos_calibrated_crime.sio -o "${TMP}/crime_sio" > "${TMP}/crime.compile.log" 2>&1 \
  || { cat "${TMP}/crime.compile.log" >&2; gate_fail "souc compile failed on pharos_calibrated_crime.sio"; }
chmod +x "${TMP}/crime_sio"
"${TMP}/crime_sio" > "${TMP}/crime.run.out" 2>&1 \
  || { cat "${TMP}/crime.run.out" >&2; gate_fail "pharos_calibrated_crime.sio failed at runtime"; }
grep -q "PHAROS_CALIBRATED_CRIME_WITNESS_PASS" "${TMP}/crime.run.out" \
  || { cat "${TMP}/crime.run.out" >&2; gate_fail "missing PHAROS_CALIBRATED_CRIME_WITNESS_PASS"; }

# --- 2. The compiler under test ------------------------------------------------

if [[ -z "${MADAROS}" ]]; then
  # bin/souc above has materialised bin/madaros-linux-x86_64 from its .gz.
  for cand in "${MADAROS_RAW_BIN:-}" "${SOUNIO_MADAROS_BIN:-}" \
              "${REPO_ROOT}/artifacts/self-hosted/madaros" "${REPO_ROOT}/bin/madaros-linux-x86_64"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then MADAROS="${cand}"; break; fi
  done
fi
[[ -n "${MADAROS}" && -x "${MADAROS}" ]] || gate_fail "no raw Madaros binary (pass --madaros PATH)"
ulimit -S -s unlimited 2>/dev/null || true

# build_with_ledger SRC TAG [compiler options...]
#   -> ${TMP}/TAG.elf and ${TMP}/TAG.ledger, both written by the compiler.
build_with_ledger() {
  local src="$1" tag="$2"; shift 2
  local elf="${TMP}/${tag}.elf" ledger="${TMP}/${tag}.ledger" log="${TMP}/${tag}.build.log"
  local rc=0
  timeout 600 "${MADAROS}" build "${src}" --target native -o "${elf}" --emit-loss-ledger "${ledger}" "$@" \
    > "${log}" 2>&1 || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    tail -20 "${log}" >&2
    gate_fail "build failed (exit ${rc}): ${MADAROS} build ${src} --emit-loss-ledger ... $*"
  fi
  require_elf "${elf}" "no ELF from: build ${src} $*"
  # The raw binary does not reject an option it does not know: it compiles and
  # exits 0. A missing ledger is therefore the only sign that this compiler has
  # no --emit-loss-ledger, and it must not pass as "nothing to verify".
  if [[ ! -s "${ledger}" ]]; then
    grep -i -m3 -E 'unknown|unsupported|unrecogni[sz]ed' "${log}" >&2 || true
    gate_fail "no ledger written: ${MADAROS} build ${src} --emit-loss-ledger ${ledger} $* exited 0 and left no ledger. Unknown or unsupported option --emit-loss-ledger: this compiler does not implement it (the raw binary ignores options it does not know)"
  fi
  chmod +x "${elf}"
}

# verify_both TAG WANT_RC LEDGER ELF [BUDGET]
#   Runs both checkers, requires exit code WANT_RC from each and identical
#   stdout. Leaves the Sounio checker's stdout in ${TMP}/TAG.verify.out.
verify_both() {
  local tag="$1" want="$2"; shift 2
  local rc_sio=0 rc_cpp=0
  "${TMP}/pharos_sio" verify-ledger "$@" > "${TMP}/${tag}.verify.out" 2> "${TMP}/${tag}.verify.err" || rc_sio=$?
  "${TMP}/pharos_cpp" verify-ledger "$@" > "${TMP}/${tag}.verify.cpp.out" 2> "${TMP}/${tag}.verify.cpp.err" || rc_cpp=$?
  if [[ "${rc_sio}" -ne "${want}" || "${rc_cpp}" -ne "${want}" ]]; then
    cat "${TMP}/${tag}.verify.out" "${TMP}/${tag}.verify.err" "${TMP}/${tag}.verify.cpp.err" >&2
    gate_fail "${tag}: expected exit ${want} from both checkers (sio=${rc_sio}, cpp=${rc_cpp})"
  fi
  cmp "${TMP}/${tag}.verify.out" "${TMP}/${tag}.verify.cpp.out" \
    || gate_fail "${tag}: stdout differs between the Sounio checker and the C++23 twin"
  require_nonempty_file "${TMP}/${tag}.verify.out" "${tag}: the checker printed nothing"
}

require_line() {  # TAG LINE: the checker's stdout has exactly this line
  grep -qxF -- "$2" "${TMP}/$1.verify.out" \
    || { cat "${TMP}/$1.verify.out" >&2; gate_fail "$1: checker output has no line '$2'"; }
}

require_failed_rule() {  # TAG RULE: the failure names this rule
  grep -qE "^failed	rule=$2	line=[0-9]+	" "${TMP}/$1.verify.out" \
    || { cat "${TMP}/$1.verify.out" >&2; gate_fail "$1: expected a failure of rule $2"; }
}

# --- 3. Real ledgers of real compilations --------------------------------------

PROGRAMS=(c02_literal_fold c04_div_const c07_common_subexpr)
ledgers=0
for name in "${PROGRAMS[@]}"; do
  src="tests/pharos_live/corpus/${name}.sio"
  require_file "${src}"

  build_with_ledger "${src}" "${name}.O0"
  verify_both "${name}.O0" 0 "${TMP}/${name}.O0.ledger" "${TMP}/${name}.O0.elf"
  require_line "${name}.O0" "optimize	0"
  require_line "${name}.O0" "stages	3"
  require_line "${name}.O0" "verdict	ADMITTED"
  # No optimiser pass ran, so nothing on this route was measured by events.
  if grep -qE '^recomputed	.*	basis=event$' "${TMP}/${name}.O0.verify.out"; then
    gate_fail "${name}.O0: a compilation without -O must not have basis=event"
  fi
  ledgers=$((ledgers + 1))

  build_with_ledger "${src}" "${name}.O1" -O
  verify_both "${name}.O1" 0 "${TMP}/${name}.O1.ledger" "${TMP}/${name}.O1.elf"
  require_line "${name}.O1" "optimize	1"
  require_line "${name}.O1" "stages	4"
  require_line "${name}.O1" "verdict	ADMITTED"
  ledgers=$((ledgers + 1))
done

# --- 4. Tampers -----------------------------------------------------------------

# The tampers start from the first -O ledger that has a loss-free event.
VICTIM=""
for name in "${PROGRAMS[@]}"; do
  if grep -qE '^event	.*	loss-free	53$' "${TMP}/${name}.O1.ledger"; then VICTIM="${name}.O1"; break; fi
done
[[ -n "${VICTIM}" ]] || gate_fail "no -O ledger of ${PROGRAMS[*]} has a loss-free event; nothing to tamper with"
V_LEDGER="${TMP}/${VICTIM}.ledger"
V_ELF="${TMP}/${VICTIM}.elf"
# The budget the untouched ledger is admitted under.
verify_both "victim.budget" 0 "${V_LEDGER}" "${V_ELF}" loss-free

# 4a. One byte of the ELF flipped.
cp "${V_ELF}" "${TMP}/flipped.elf"
elf_size="$(stat -c %s "${V_ELF}")"
off=$((elf_size / 2))
orig="$(od -An -tu1 -j "${off}" -N1 "${V_ELF}" | tr -d ' \n')"
printf "$(printf '\\%03o' $((orig ^ 1)))" | dd of="${TMP}/flipped.elf" bs=1 seek="${off}" conv=notrunc status=none
[[ "$(stat -c %s "${TMP}/flipped.elf")" == "${elf_size}" ]] || gate_fail "byte flip changed the ELF size"
if cmp -s "${V_ELF}" "${TMP}/flipped.elf"; then gate_fail "byte flip did not change the ELF"; fi
verify_both "tamper.elf" 3 "${V_LEDGER}" "${TMP}/flipped.elf" loss-free
require_failed_rule "tamper.elf" 9

# 4b. The grade of one event edited upward. The bits stay 53, so the pair is
# still a valid grade and the refusal is about the claim, not the syntax.
awk -F'\t' -v OFS='\t' '!done && $1 == "event" && $7 == "loss-free" { $7 = "reassociation"; done = 1 } { print }' \
  "${V_LEDGER}" > "${TMP}/tamper.grade.ledger"
if cmp -s "${V_LEDGER}" "${TMP}/tamper.grade.ledger"; then gate_fail "grade edit did not change the ledger"; fi
verify_both "tamper.grade" 3 "${TMP}/tamper.grade.ledger" "${V_ELF}" loss-free
require_failed_rule "tamper.grade" 5

# 4c. A stage line deleted.
grep -v '^stage	110	' "${V_LEDGER}" > "${TMP}/tamper.stage.ledger"
if cmp -s "${V_LEDGER}" "${TMP}/tamper.stage.ledger"; then gate_fail "the ledger had no stage 110 line to delete"; fi
verify_both "tamper.stage" 3 "${TMP}/tamper.stage.ledger" "${V_ELF}" loss-free
require_failed_rule "tamper.stage" 2

# 4d. Code generation rewritten to basis none, with its grade and the verdict
# line made consistent with that. Every rule holds; the ledger then says that a
# stage was not measured, and that is refused whatever the budget.
awk -F'\t' -v OFS='\t' '
  $1 == "stage" && $2 == "130" { $4 = "none"; $5 = "unaccounted-silence"; $6 = "0" }
  $1 == "verdict" { $2 = "unaccounted-silence"; $3 = "0"; $4 = "basis=none" }
  { print }' "${V_LEDGER}" > "${TMP}/tamper.none.ledger"
verify_both "tamper.none" 2 "${TMP}/tamper.none.ledger" "${V_ELF}"
require_line "tamper.none" "verdict	REFUSED_SILENCE"
verify_both "tamper.none.budget" 2 "${TMP}/tamper.none.ledger" "${V_ELF}" unaccounted-silence
require_line "tamper.none.budget" "verdict	REFUSED_SILENCE"

# 4e. Basis swap: front end, lowering and code generation rewritten from
# `census` to `event`, and the verdict line with them. Nothing else changes, and
# nothing else needs to: the ledger recomputes. It is refused because those
# stages are not instrumented, so the compiler never writes `event` for them.
census_stages="$(grep -cE '^stage	(100|110|130)	[a-z]+	census	' "${V_LEDGER}" || true)"
[[ "${census_stages}" -eq 3 ]] || gate_fail "expected three census stages in ${VICTIM}.ledger, found ${census_stages}"
grep -qE '^verdict	.*	basis=census	' "${V_LEDGER}" || gate_fail "${VICTIM}.ledger: the verdict basis is not census"
awk -F'\t' -v OFS='\t' '
  $1 == "stage" && $4 == "census" { $4 = "event" }
  $1 == "verdict" && $4 == "basis=census" { $4 = "basis=event" }
  { print }' "${V_LEDGER}" > "${TMP}/tamper.basis.ledger"
if grep -q 'census' "${TMP}/tamper.basis.ledger"; then gate_fail "basis swap left a census in the ledger"; fi
[[ "$(grep -cE '^stage	[0-9]+	[a-z]+	event	' "${TMP}/tamper.basis.ledger" || true)" -eq 4 ]] \
  || gate_fail "basis swap did not produce four event stages"
grep -qE '^verdict	.*	basis=event	' "${TMP}/tamper.basis.ledger" || gate_fail "basis swap did not change the verdict line"
verify_both "tamper.basis" 3 "${TMP}/tamper.basis.ledger" "${V_ELF}"
require_failed_rule "tamper.basis" 3
verify_both "tamper.basis.budget" 3 "${TMP}/tamper.basis.ledger" "${V_ELF}" loss-free
require_failed_rule "tamper.basis.budget" 3

# 4f. Paths that are not a ledger or not an ELF (carried over from the
# missing-file checks of the earlier checker, a45d157fc8): a missing ledger, a
# directory where the ledger should be, a missing ELF and a directory where the
# ELF should be are all refused as malformed by both executables. So is an empty
# ledger. The earlier trace format admitted an empty file (a trace with no
# pass); a ledger with no stage line says that nothing was measured, and that is
# never admitted.
: > "${TMP}/empty.ledger"
verify_both "path.missing_ledger" 3 "${TMP}/does_not_exist.ledger" "${V_ELF}"
verify_both "path.dir_as_ledger" 3 "${TMP}" "${V_ELF}"
verify_both "path.missing_elf" 3 "${V_LEDGER}" "${TMP}/does_not_exist.elf"
verify_both "path.dir_as_elf" 3 "${V_LEDGER}" "${TMP}"
verify_both "path.empty_ledger" 3 "${TMP}/empty.ledger" "${V_ELF}"
verify_both "path.empty_ledger.budget" 3 "${TMP}/empty.ledger" "${V_ELF}" unaccounted-silence

# --- 5. Over budget, on a ledger the compiler wrote ------------------------------

FIXTURE="scripts/ci/fixtures/sco_exact_integral_center/enforce.sio"
require_file "${FIXTURE}"
export SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1
build_with_ledger "${FIXTURE}" "center.O1" -O
unset SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER
verify_both "center" 0 "${TMP}/center.O1.ledger" "${TMP}/center.O1.elf"
center_grade="$(awk -F'\t' '$1 == "recomputed" { print ($2 == "precision-demotion") ? $2 ":" $3 : $2 }' "${TMP}/center.verify.out")"
require_nonempty "${center_grade}" "center: no recomputed line in the checker output"
[[ "${center_grade}" != "loss-free" ]] \
  || gate_fail "center: the research pass was on and the ledger composes to loss-free; there is no loss to be over budget with"
verify_both "center.over" 1 "${TMP}/center.O1.ledger" "${TMP}/center.O1.elf" loss-free
require_line "center.over" "verdict	REFUSED_BUDGET"
verify_both "center.within" 0 "${TMP}/center.O1.ledger" "${TMP}/center.O1.elf" "${center_grade}"
require_line "center.within" "verdict	ADMITTED"

echo "PHAROS_LOSS_LEDGER_GATE_OK ledgers=${ledgers} tampers=5 basis_swap=refused bad_paths=6 over_budget=${center_grade} victim=${VICTIM} madaros=${MADAROS}"
gate_pass "pharos_loss_ledger_gate"
