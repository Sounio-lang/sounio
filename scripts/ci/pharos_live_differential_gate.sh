#!/usr/bin/env bash
# Pharos Live differential gate.
#
# For every program in tests/pharos_live/corpus/ this builds the program twice
# with the raw Madaros binary, once without -O and once with -O, runs both, and
# compares what they print. The programs print the raw bits of f64 results, so
# "same output" means "same bits".
#
# The claim it tests: an optimiser that reports no lossy rewrite must not change
# a floating-point result. Until the compiler emits a ledger, every program is
# required to match. Once --emit-loss-ledger exists (--ledger), a program whose
# optimiser events compose above loss-free is reported as GRADED instead of
# being required to match, and a mismatch under a loss-free ledger is
# PHAROS_LEDGER_FALSIFIED.
#
# One corpus program is known to print different bits with -O, by a rewrite the
# ledger grades: c13_nan_payload_commute (the common-subexpression pass merges
# `b + a` into `a + b`, which changes the payload of a NaN result; found by an
# independent review). Such programs are listed in GRADED_EXPECTED with the
# grade the optimiser stage must have. With --ledger the program must differ
# AND be graded exactly so; if it stops differing it has lost its subject and
# the gate fails. Without --ledger it cannot be judged, and it is not skipped
# silently: the gate prints a NEEDS_LEDGER line for it and counts it in the
# final line (needs_ledger=).
#
# --research-center adds the positive control (it implies --ledger). The
# compiler already contains one rewrite that changes float bits: the research
# pass behind SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1 turns (a+b)+c into
# a+(b+c). On scripts/ci/fixtures/sco_exact_integral_center/enforce.sio the
# build without -O prints 0.000000 and the -O build with the variable prints
# 1.000000. The control requires that difference AND a ledger that grades the
# optimiser stage `reassociation`. A difference under a loss-free ledger is
# PHAROS_LEDGER_FALSIFIED; no difference means the control lost its subject.
# Nothing is planted: the rewrite is the compiler's own.
#
# Usage:
#   bash scripts/ci/pharos_live_differential_gate.sh [--madaros PATH] [--ledger] [--research-center]
#   bash scripts/ci/pharos_live_differential_gate.sh --self-test [--madaros PATH]
#
# The raw binary is used because bin/madaros refuses -O (bin/madaros:682).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "pharos_live_differential_gate"

MADAROS=""
SELF_TEST=0
USE_LEDGER=0
RESEARCH_CENTER=0
BUILD_ENV=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --madaros) MADAROS="$2"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    --ledger) USE_LEDGER=1; shift ;;
    --research-center) RESEARCH_CENTER=1; USE_LEDGER=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

if [[ -z "${MADAROS}" ]]; then
  . "${SCRIPT_DIR}/../lib/resolve_madaros.sh"
  MADAROS="${MADAROS_BIN:-}"
fi
[[ -n "${MADAROS}" && -x "${MADAROS}" ]] || gate_fail "no Madaros raw binary (pass --madaros PATH)"

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
ulimit -S -s unlimited 2>/dev/null || true

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# build_and_run SRC TAG [-O]  ->  ${TMP}/TAG.out holds stdout and the exit code.
build_and_run() {
  local src="$1" tag="$2"; shift 2
  local elf="${TMP}/${tag}.elf" log="${TMP}/${tag}.build.log"
  local extra=("$@")
  if [[ "${USE_LEDGER}" -eq 1 && " ${extra[*]:-} " == *" -O "* ]]; then
    extra+=(--emit-loss-ledger "${TMP}/${tag}.ledger")
  fi
  env "${BUILD_ENV[@]}" timeout 300 "${MADAROS}" build "${src}" --target native -o "${elf}" "${extra[@]}" >"${log}" 2>&1 \
    || { tail -20 "${log}" >&2; gate_fail "build failed: ${src} ${extra[*]:-}"; }
  [[ -s "${elf}" ]] || gate_fail "no ELF produced: ${src} ${extra[*]:-}"
  # The raw binary writes small outputs through its buffered path at mode 644
  # (measured 2027-01-01: 8,648-byte ELF, mode 644; a 16,840-byte one, mode 755).
  # bin/madaros sets the bit for the public route; this gate calls the raw binary.
  chmod +x "${elf}"
  local rc=0
  timeout 60 "${elf}" >"${TMP}/${tag}.out" 2>&1 || rc=$?
  printf 'exit=%s\n' "${rc}" >>"${TMP}/${tag}.out"
}

# optimiser_grade LEDGER -> prints the grade of stage 120 (optimizer).
optimiser_grade() {
  awk -F'\t' '$1=="stage" && $2=="120" {print $5; found=1} END{if(!found) print "missing"}' "$1"
}

# compare_program SRC -> 0 same, 1 different, 2 graded (different allowed).
compare_program() {
  local src="$1" name
  name="$(basename "${src}" .sio)"
  build_and_run "${src}" "${name}.O0"
  build_and_run "${src}" "${name}.O1" -O
  local grade=""
  if [[ "${USE_LEDGER}" -eq 1 ]]; then
    # The ledger is read whether or not the outputs agree: a -O build that
    # wrote no ledger, or one without an optimiser stage, is not evidence.
    [[ -s "${TMP}/${name}.O1.ledger" ]] || gate_fail "${name}: the -O build wrote no ledger"
    grade="$(optimiser_grade "${TMP}/${name}.O1.ledger")"
    [[ "${grade}" != "missing" ]] || gate_fail "${name}: the -O ledger has no optimiser stage (stage 120)"
  fi
  if cmp -s "${TMP}/${name}.O0.out" "${TMP}/${name}.O1.out"; then
    return 0
  fi
  if [[ "${USE_LEDGER}" -eq 1 ]]; then
    if [[ "${grade}" != "loss-free" ]]; then
      echo "GRADED ${name} optimizer=${grade}"
      diff "${TMP}/${name}.O0.out" "${TMP}/${name}.O1.out" | head -6 || true
      return 2
    fi
  fi
  echo "MISMATCH ${name}: first differing lines (without -O | with -O):" >&2
  diff "${TMP}/${name}.O0.out" "${TMP}/${name}.O1.out" | head -6 >&2 || true
  return 1
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
  # The comparison must be able to fail. Two different programs stand in for
  # "the two builds disagree": same build flags, outputs that differ in one bit.
  cat >"${TMP}/st_a.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div {
    print_int(f64_to_bits(0.1 + 0.2) as i64)
    print("\n")
    0
}
EOF
  cat >"${TMP}/st_b.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div {
    print_int(f64_to_bits(0.3) as i64)
    print("\n")
    0
}
EOF
  build_and_run "${TMP}/st_a.sio" "st_a"
  build_and_run "${TMP}/st_b.sio" "st_b"
  if cmp -s "${TMP}/st_a.out" "${TMP}/st_b.out"; then
    gate_fail "self-test: 0.1 + 0.2 and 0.3 printed the same bits; the comparison cannot detect a one-ulp change"
  fi
  build_and_run "${TMP}/st_a.sio" "st_a2"
  cmp -s "${TMP}/st_a.out" "${TMP}/st_a2.out" \
    || gate_fail "self-test: the same program built twice printed different output"
  echo "PHAROS_LIVE_DIFFERENTIAL_SELF_TEST_OK one_ulp_detected=1 repeat_stable=1"
  gate_pass "pharos_live_differential_gate"
  exit 0
fi

mapfile -t CORPUS < <(git -c core.preloadIndex=false ls-files --cached --others --exclude-standard 'tests/pharos_live/corpus/*.sio' | sort)
[[ "${#CORPUS[@]}" -ge 13 ]] || gate_fail "corpus has ${#CORPUS[@]} programs, expected at least 13"

# Programs whose -O output is known to differ, and the grade their optimiser
# stage must carry. Every other program must print the same bits.
declare -A GRADED_EXPECTED=(
  [c13_nan_payload_commute]=rounding-shift
)
for name in "${!GRADED_EXPECTED[@]}"; do
  [[ -f "tests/pharos_live/corpus/${name}.sio" ]] || gate_fail "GRADED_EXPECTED names ${name}, which is not in the corpus"
done

same=0; graded=0; failed=0; needs_ledger=0
for src in "${CORPUS[@]}"; do
  name="$(basename "${src}" .sio)"
  want="${GRADED_EXPECTED[${name}]:-}"
  if [[ -n "${want}" && "${USE_LEDGER}" -eq 0 ]]; then
    echo "NEEDS_LEDGER ${name}: not compared in this run; its -O output differs by a rewrite the ledger grades ${want}, which only --ledger can check"
    needs_ledger=$((needs_ledger + 1))
    continue
  fi
  rc=0
  compare_program "${src}" || rc=$?
  if [[ -n "${want}" ]]; then
    if [[ "${rc}" -eq 0 ]]; then
      gate_fail "${name}: the -O and non -O builds print the same bits; the program is listed as differing (${want}) and has lost its subject"
    fi
    if [[ "${rc}" -eq 2 ]]; then
      got="$(optimiser_grade "${TMP}/${name}.O1.ledger")"
      [[ "${got}" == "${want}" ]] || gate_fail "${name}: optimiser stage graded '${got}', expected ${want}"
    fi
  fi
  case "${rc}" in
    0) same=$((same + 1)) ;;
    2) graded=$((graded + 1)) ;;
    *) failed=$((failed + 1)) ;;
  esac
done

if [[ "${failed}" -ne 0 ]]; then
  if [[ "${USE_LEDGER}" -eq 1 ]]; then
    echo "PHAROS_LEDGER_FALSIFIED programs=${failed}" >&2
  fi
  gate_fail "${failed} program(s) print different bits with -O while no lossy rewrite was reported"
fi

positive_control=0
if [[ "${RESEARCH_CENTER}" -eq 1 ]]; then
  FIX=scripts/ci/fixtures/sco_exact_integral_center/enforce.sio
  [[ -f "${FIX}" ]] || gate_fail "missing fixture ${FIX}"
  build_and_run "${FIX}" "center.O0"
  BUILD_ENV=(SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1)
  build_and_run "${FIX}" "center.O1" -O
  BUILD_ENV=()
  [[ -s "${TMP}/center.O1.ledger" ]] || gate_fail "positive control: the -O build wrote no ledger"
  cgrade="$(optimiser_grade "${TMP}/center.O1.ledger")"
  if cmp -s "${TMP}/center.O0.out" "${TMP}/center.O1.out"; then
    gate_fail "positive control: the research rewrite changed no output (both print '$(head -n1 "${TMP}/center.O0.out")'); the control has lost its subject"
  fi
  if [[ "${cgrade}" == "loss-free" ]]; then
    echo "PHAROS_LEDGER_FALSIFIED positive control: outputs differ ('$(head -n1 "${TMP}/center.O0.out")' against '$(head -n1 "${TMP}/center.O1.out")') under a loss-free optimiser stage" >&2
    gate_fail "the ledger reports no loss for a rewrite that changed the result"
  fi
  [[ "${cgrade}" == "reassociation" ]] || gate_fail "positive control: optimiser stage graded '${cgrade}', expected reassociation"
  n1="$(awk -F'\t' '$1=="event" && $2=="1" && $7=="reassociation"' "${TMP}/center.O1.ledger" | wc -l)"
  [[ "${n1}" -ge 1 ]] || gate_fail "positive control: no reassociation event from pass 1 (integral_center) in the ledger"
  # Third leg: the same lossy rewrite with its reporter silenced. The result
  # still changes, and the ledger must not read loss-free: the closure check
  # sees the changed digest with no note and records unaccounted-silence.
  BUILD_ENV=(SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1 SOUNIO_LOSS_LEDGER_SILENCE_PASS=1)
  build_and_run "${FIX}" "center.silenced" -O
  BUILD_ENV=()
  [[ -s "${TMP}/center.silenced.ledger" ]] || gate_fail "positive control: the silenced build wrote no ledger"
  sgrade="$(optimiser_grade "${TMP}/center.silenced.ledger")"
  cmp -s "${TMP}/center.O1.out" "${TMP}/center.silenced.out" \
    || gate_fail "positive control: silencing the reporter changed the program's output"
  cmp -s "${TMP}/center.O1.elf" "${TMP}/center.silenced.elf" \
    || gate_fail "positive control: silencing the reporter changed the ELF"
  if [[ "${sgrade}" == "loss-free" ]]; then
    echo "PHAROS_LEDGER_FALSIFIED positive control: a lossy rewrite with a silenced reporter reads loss-free" >&2
    gate_fail "a silenced reporter hid a real loss"
  fi
  [[ "${sgrade}" == "unaccounted-silence" ]] || gate_fail "positive control: silenced reporter graded '${sgrade}', expected unaccounted-silence"
  echo "POSITIVE_CONTROL without_O='$(head -n1 "${TMP}/center.O0.out")' with_O_research='$(head -n1 "${TMP}/center.O1.out")' optimizer=${cgrade} pass1_events=${n1} silenced_reporter=${sgrade}"
  positive_control=1
fi

echo "PHAROS_LIVE_DIFFERENTIAL_GATE_OK programs=${#CORPUS[@]} same=${same} graded=${graded} ledger=${USE_LEDGER} positive_control=${positive_control} needs_ledger=${needs_ledger}"
gate_pass "pharos_live_differential_gate"
