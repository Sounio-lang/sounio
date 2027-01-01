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
# Usage:
#   bash scripts/ci/pharos_live_differential_gate.sh [--madaros PATH] [--ledger]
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
while [[ $# -gt 0 ]]; do
  case "$1" in
    --madaros) MADAROS="$2"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    --ledger) USE_LEDGER=1; shift ;;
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
  timeout 300 "${MADAROS}" build "${src}" --target native -o "${elf}" "${extra[@]}" >"${log}" 2>&1 \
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
  if cmp -s "${TMP}/${name}.O0.out" "${TMP}/${name}.O1.out"; then
    return 0
  fi
  if [[ "${USE_LEDGER}" -eq 1 ]]; then
    local grade
    grade="$(optimiser_grade "${TMP}/${name}.O1.ledger")"
    if [[ "${grade}" != "loss-free" && "${grade}" != "missing" ]]; then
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
[[ "${#CORPUS[@]}" -ge 12 ]] || gate_fail "corpus has ${#CORPUS[@]} programs, expected at least 12"

same=0; graded=0; failed=0
for src in "${CORPUS[@]}"; do
  rc=0
  compare_program "${src}" || rc=$?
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

echo "PHAROS_LIVE_DIFFERENTIAL_GATE_OK programs=${#CORPUS[@]} same=${same} graded=${graded} ledger=${USE_LEDGER}"
gate_pass "pharos_live_differential_gate"
