#!/usr/bin/env bash
# Pharos Live unchanged-bytes gate.
#
# The loss ledger must cost nothing when it is not asked for: with neither
# --emit-loss-ledger nor --max-loss, a compiler that carries the ledger emits
# the same ELF, byte for byte, as a compiler built from the base without it.
#
# This gate builds a fixed set of programs with both compilers, with and
# without -O and with no ledger flag, and compares the ELFs with cmp.
#
# It also runs a control: the two compilers must disagree with themselves when
# the program differs, so that "identical" is not an artefact of cmp reading two
# empty or missing files.
#
# Usage:
#   bash scripts/ci/pharos_live_unchanged_bytes_gate.sh --base PATH --new PATH
#
# Both paths are raw Madaros binaries (bin/madaros refuses -O, bin/madaros:682).
# A difference that is explained by a change other than the ledger (a compiler
# fix that alters code generation) is a real difference: this gate reports it
# and fails, and the program is then either removed from the set with the
# reason written here, or the base is rebuilt to include that change.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "pharos_live_unchanged_bytes_gate"

BASE=""
NEW=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE="$2"; shift 2 ;;
    --new) NEW="$2"; shift 2 ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done
[[ -n "${BASE}" && -x "${BASE}" ]] || gate_fail "no base compiler (pass --base PATH)"
[[ -n "${NEW}" && -x "${NEW}" ]] || gate_fail "no new compiler (pass --new PATH)"

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
ulimit -S -s unlimited 2>/dev/null || true
# The ledger's own switches must be absent, or this is not the claim under test.
unset SOUNIO_LOSS_LEDGER_SILENCE_PASS SOUNIO_LOSS_LEDGER_TEST_CAPACITY SOUNIO_LOSS_LEDGER_DEBUG

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# build COMPILER SRC OUT [-O]
build() {
  local cc="$1" src="$2" out="$3"; shift 3
  rm -f "${out}"
  timeout 300 "${cc}" build "${src}" --target native -o "${out}" "$@" >"${out}.log" 2>&1 \
    || { tail -20 "${out}.log" >&2; gate_fail "build failed: ${cc} ${src} $*"; }
  [[ -s "${out}" ]] || gate_fail "no ELF produced: ${cc} ${src} $*"
  [[ "$(head -c4 "${out}" | od -An -tx1 | tr -d ' \n')" == "7f454c46" ]] || gate_fail "not an ELF: ${out}"
}

mapfile -t PROGRAMS < <(
  git -c core.preloadIndex=false ls-files --cached --others --exclude-standard 'tests/pharos_live/corpus/*.sio' | sort
  printf '%s\n' examples/hello.sio examples/epistemic_bmi.sio scripts/ci/fixtures/sco_exact_integral_center/enforce.sio
)
[[ "${#PROGRAMS[@]}" -ge 15 ]] || gate_fail "program set has ${#PROGRAMS[@]} entries, expected at least 15"

same=0
different=0
for src in "${PROGRAMS[@]}"; do
  [[ -f "${src}" ]] || gate_fail "missing program: ${src}"
  name="$(basename "${src}" .sio)"
  for opt in O0 O1; do
    flags=()
    [[ "${opt}" == "O1" ]] && flags=(-O)
    build "${BASE}" "${src}" "${TMP}/${name}.${opt}.base" "${flags[@]}"
    build "${NEW}" "${src}" "${TMP}/${name}.${opt}.new" "${flags[@]}"
    if cmp -s "${TMP}/${name}.${opt}.base" "${TMP}/${name}.${opt}.new"; then
      same=$((same + 1))
    else
      different=$((different + 1))
      echo "DIFFERENT ${src} ${opt}: base $(sha256sum "${TMP}/${name}.${opt}.base" | cut -c1-16) new $(sha256sum "${TMP}/${name}.${opt}.new" | cut -c1-16)" >&2
    fi
  done
done

# Control: two different programs must give different ELFs from the same
# compiler, and -O must change at least one ELF of the set. Otherwise "same"
# above would also be reported by a compiler that ignores its input or -O.
first="$(basename "${PROGRAMS[0]}" .sio)"
second="$(basename "${PROGRAMS[1]}" .sio)"
cmp -s "${TMP}/${first}.O0.new" "${TMP}/${second}.O0.new" \
  && gate_fail "control: ${first} and ${second} compile to the same ELF"
opt_changes=0
for src in "${PROGRAMS[@]}"; do
  name="$(basename "${src}" .sio)"
  cmp -s "${TMP}/${name}.O0.new" "${TMP}/${name}.O1.new" || opt_changes=$((opt_changes + 1))
done
[[ "${opt_changes}" -ge 1 ]] || gate_fail "control: -O changed no ELF of the set, so the -O half compares nothing"

total=$((same + different))
[[ "${different}" -eq 0 ]] || gate_fail "${different} of ${total} ELFs differ between base and new with no ledger flag"
echo "PHAROS_LIVE_UNCHANGED_BYTES_GATE_OK programs=${#PROGRAMS[@]} compared=${total} same=${same} opt_changes=${opt_changes}"
gate_pass "pharos_live_unchanged_bytes_gate"
