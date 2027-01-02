#!/usr/bin/env bash
# Pharos Live refusal gate (Task 6).
#
# `madaros build ... --max-loss=<grade>` refuses a compilation whose loss ledger
# composes above the budget: error[E448], exit 1, and nothing on disk changes.
# (The plan names the code E446; E446 and E447 belong to ADR-034, so the next
# free code in the range is used.)
#
# Every refusal is classified by scripts/lib/classify_compile.sh, so that a
# crash, a timeout or a silent exit is never read as a refusal.
#
#   1. within budget: admitted, same ELF as without the option, mode 755, the
#      ledger's verdict line carries the budget; both spellings
#      (--max-loss=<g>, --max-loss <g>);
#   2. a budget without --emit-loss-ledger records and writes no ledger;
#   3. a silenced reporter (SOUNIO_LOSS_LEDGER_SILENCE_PASS, which changes the
#      report only) is refused under --max-loss=loss-free; afterwards there is
#      no ELF, no ledger and no temporary file, ALSO when an ELF, a ledger or
#      both were there before: an old pair left in place would still verify
#      together after the refusal (independent review, 2027-01-01). The same
#      holds for a compilation that fails for another reason once the command
#      line was accepted (a type error). A usage error touches nothing;
#   4. --max-loss=unaccounted-silence admits the silenced build;
#   5. real losses: an `as f32` cast, and f32 declarations with no cast, are
#      refused under loss-free and admitted under rounding-shift and under
#      precision-demotion:24; a float `b + a` merged into `a + b` by cse is
#      refused under loss-free and admitted under rounding-shift; the research
#      reassociation is refused under rounding-shift and admitted under
#      reassociation; the diagnostic names the pass;
#   6. a grade the checker's parse_grade rejects is a usage error before
#      anything is compiled (Review Focus 2), as are a missing value, a
#      misspelt option and the option given twice;
#   7. ledger overflow refuses with E448, with and without a budget (Review
#      Focus 3), shown by lowering the capacity with
#      SOUNIO_LOSS_LEDGER_TEST_CAPACITY=1; its first line says that the ledger
#      overflowed, which structure and its capacity, and does not say "budget
#      exceeded";
#   8. the option is forwarded by bin/souc compile and refused outside `build`.
#
# Usage: bash scripts/ci/pharos_live_refusal_gate.sh [--madaros PATH]
# PATH is a raw Madaros binary (bin/madaros refuses -O, bin/madaros:682).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "pharos_live_refusal_gate"

CODE="E448"

MADAROS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --madaros) [[ $# -ge 2 ]] || gate_fail "--madaros needs a path"; MADAROS="$2"; shift 2 ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done
if [[ -z "${MADAROS}" ]]; then
  . "${SCRIPT_DIR}/../lib/resolve_madaros.sh"
  MADAROS="${MADAROS_BIN:-}"
fi
[[ -n "${MADAROS}" && -x "${MADAROS}" ]] || gate_fail "no Madaros raw binary (pass --madaros PATH)"
MADAROS="$(realpath "${MADAROS}")"

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-${REPO_ROOT}/stdlib}"
unset SOUNIO_MODULE_IR_CACHE_DIR SOUNIO_NATIVE_CODE_CACHE_DIR SOUNIO_LOSS_LEDGER_SILENCE_PASS \
      SOUNIO_LOSS_LEDGER_TEST_CAPACITY SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER || true
ulimit -S -s unlimited 2>/dev/null || true

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# raw TAG [ENV=VAL ...] -- ARGS...  -> RC and ${TMP}/TAG.log
RC=0
raw() {
  local tag="$1"; shift
  local envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
  [[ "${1:-}" == "--" ]] && shift
  RC=0
  env "${envs[@]}" timeout 300 "${MADAROS}" "$@" >"${TMP}/${tag}.log" 2>&1 || RC=$?
}

# admitted TAG ELF [ENV=VAL ...] -- ARGS...
admitted() {
  local tag="$1" elf="$2"; shift 2
  rm -f "${elf}"
  raw "${tag}" "$@"
  if [[ "${RC}" -ne 0 ]]; then
    tail -12 "${TMP}/${tag}.log" >&2
    gate_fail "${tag}: expected the build to be admitted, exit ${RC}"
  fi
  [[ -s "${elf}" ]] || gate_fail "${tag}: admitted, but no ELF at ${elf}"
  [[ "$(head -c4 "${elf}" | od -An -tx1 | tr -d ' \n')" == "7f454c46" ]] || gate_fail "${tag}: not an ELF: ${elf}"
  [[ "$(stat -c %a "${elf}")" == "755" ]] || gate_fail "${tag}: the ELF has mode $(stat -c %a "${elf}"), expected 755"
  [[ ! -e "${elf}.pharos-tmp" ]] || gate_fail "${tag}: the temporary ELF was left behind"
  if grep -q "error\[${CODE}\]" "${TMP}/${tag}.log"; then gate_fail "${tag}: admitted, yet the log has error[${CODE}]"; fi
}

DIAG_RE="^error\\[${CODE}\\]: loss budget exceeded: composed [a-z-]+(:[0-9]+)?, budget [a-z-]+(:[0-9]+)?; first offending event pass=[a-z0-9_]+ fn=-?[0-9]+ site=-?[0-9]+\$"

# refused TAG OUT [ENV=VAL ...] -- ARGS...
#   A refusal by the loss budget: class REFUSED (exit 1..123, a diagnostic, no
#   artifact at OUT), the code, exit status 1 exactly, and the diagnostic line
#   in the documented shape (REFUSAL_RE; the budget shape unless a section
#   sets the shape of an incomplete ledger).
REFUSAL_RE="${DIAG_RE}"
refused() {
  local tag="$1" out="$2"; shift 2
  raw "${tag}" "$@"
  if ! sounio_expect_refusal "${RC}" "${TMP}/${tag}.log" "${out}" "${CODE}"; then
    tail -12 "${TMP}/${tag}.log" >&2
    gate_fail "${tag}: expected a refusal with ${CODE}, got $(sounio_refusal_reason)"
  fi
  [[ "${RC}" -eq 1 ]] || gate_fail "${tag}: a budget refusal must exit 1, got ${RC}"
  [[ "$(grep -c "error\[${CODE}\]" "${TMP}/${tag}.log")" -eq 1 ]] \
    || { grep -n "${CODE}" "${TMP}/${tag}.log" >&2 || true; gate_fail "${tag}: expected exactly one ${CODE} line"; }
  [[ "$(grep -cE "${REFUSAL_RE}" "${TMP}/${tag}.log")" -eq 1 ]] \
    || { grep -n "${CODE}" "${TMP}/${tag}.log" >&2 || true; gate_fail "${tag}: expected exactly one ${CODE} line in the documented shape"; }
  # The decision is taken before code generation: nothing was emitted.
  if grep -qE 'native_v2_compile: emitted|^Written to |Loss ledger written' "${TMP}/${tag}.log"; then
    gate_fail "${tag}: the compiler reports an emitted file in a refused compilation"
  fi
}

diag() { grep -E "^error\\[${CODE}\\]" "${TMP}/$1.log"; }

# usage_error TAG OUT MARKER ARGS...
usage_error() {
  local tag="$1" out="$2" marker="$3"; shift 3
  raw "${tag}" -- "$@"
  sounio_classify_compile "${RC}" "${TMP}/${tag}.log" "${out}"
  if [[ "${SOUNIO_CC_CLASS}" != "REFUSED" ]]; then
    tail -8 "${TMP}/${tag}.log" >&2
    gate_fail "${tag}: expected a usage error, got $(sounio_refusal_reason): $*"
  fi
  [[ "${RC}" -eq 2 ]] || gate_fail "${tag}: a usage error must exit 2, got ${RC}"
  grep -qF -- "${marker}" "${TMP}/${tag}.log" \
    || { tail -8 "${TMP}/${tag}.log" >&2; gate_fail "${tag}: the usage error does not say '${marker}'"; }
  if grep -qE 'imported_compile: lower_begin|Merged IR: ' "${TMP}/${tag}.log"; then
    gate_fail "${tag}: the compiler started compiling before it refused the command line"
  fi
  if grep -q "error\[${CODE}\]" "${TMP}/${tag}.log"; then gate_fail "${tag}: a usage error must not be reported as ${CODE}"; fi
}

verdict() { tail -n1 "$1"; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
nothing_left() {  # TAG PATH...
  local tag="$1"; shift
  local p
  for p in "$@"; do
    [[ ! -e "${p}" ]] || gate_fail "${tag}: ${p} exists after a refused compilation"
  done
}

C04=tests/pharos_live/corpus/c04_div_const.sio
C01=tests/pharos_live/corpus/c01_cancellation.sio
FIX=scripts/ci/fixtures/sco_exact_integral_center/enforce.sio
require_file "${C04}"; require_file "${C01}"; require_file "${FIX}"

# --- 1. Within budget ------------------------------------------------------------

admitted c04.plain "${TMP}/c04.plain.elf" -- build "${C04}" --target native -o "${TMP}/c04.plain.elf" -O
# The raw binary leaves the mode of an unrecorded build as it always did.
admitted c04.eq "${TMP}/c04.eq.elf" -- build "${C04}" --target native -o "${TMP}/c04.eq.elf" -O --max-loss=loss-free \
  --emit-loss-ledger "${TMP}/c04.eq.ledger"
cmp -s "${TMP}/c04.eq.elf" "${TMP}/c04.plain.elf" || gate_fail "c04.eq: the ELF differs when --max-loss is given"
[[ "$(verdict "${TMP}/c04.eq.ledger")" == $'verdict\tloss-free\t53\tbasis=census\tbudget=loss-free\tADMITTED' ]] \
  || gate_fail "c04.eq: verdict line is '$(verdict "${TMP}/c04.eq.ledger")'"
[[ "$(awk -F'\t' '$1=="elf_sha256"{print $2}' "${TMP}/c04.eq.ledger")" == "$(sha_of "${TMP}/c04.eq.elf")" ]] \
  || gate_fail "c04.eq: the ledger does not name the ELF"
admitted c04.sp "${TMP}/c04.sp.elf" -- build "${C04}" --target native -o "${TMP}/c04.sp.elf" -O --max-loss loss-free \
  --emit-loss-ledger "${TMP}/c04.sp.ledger"
cmp -s "${TMP}/c04.sp.ledger" "${TMP}/c04.eq.ledger" || gate_fail "c04.sp: '--max-loss <grade>' and '--max-loss=<grade>' give different ledgers"
cmp -s "${TMP}/c04.sp.elf" "${TMP}/c04.plain.elf" || gate_fail "c04.sp: the ELF differs"
# The option before the source, output as second positional.
rm -f "${TMP}/c04.pos.elf"
raw c04.pos -- build --max-loss reassociation "${C04}" "${TMP}/c04.pos.elf" --target native -O
[[ "${RC}" -eq 0 && -s "${TMP}/c04.pos.elf" ]] \
  || { tail -8 "${TMP}/c04.pos.log" >&2; gate_fail "c04.pos: 'build --max-loss G SRC OUT' did not write OUT (exit ${RC})"; }
cmp -s "${TMP}/c04.pos.elf" "${TMP}/c04.plain.elf" || gate_fail "c04.pos: the ELF differs"

# --- 2. A budget without a ledger path ---------------------------------------------

before="$(cd "${TMP}" && ls -A | LC_ALL=C sort)"
admitted c04.nol "${TMP}/c04.nol.elf" -- build "${C04}" --target native -o "${TMP}/c04.nol.elf" -O --max-loss=loss-free
cmp -s "${TMP}/c04.nol.elf" "${TMP}/c04.plain.elf" || gate_fail "c04.nol: the ELF differs"
after="$(cd "${TMP}" && ls -A | LC_ALL=C sort)"
extra="$(comm -13 <(printf '%s\n' "${before}") <(printf '%s\n' "${after}") | tr '\n' ' ')"
[[ "${extra}" == "c04.nol.elf c04.nol.log " ]] || gate_fail "c04.nol: a budget without --emit-loss-ledger created: ${extra}"

# --- 3. A silenced reporter is refused ----------------------------------------------

X="${TMP}/sil.elf"; L="${TMP}/sil.ledger"
refused sil "${X}" SOUNIO_LOSS_LEDGER_SILENCE_PASS=11 -- build "${C04}" --target native -o "${X}" -O --max-loss=loss-free --emit-loss-ledger "${L}"
nothing_left sil "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
diag sil | grep -q 'composed unaccounted-silence, budget loss-free; first offending event pass=dce fn=[0-9]* site=-1$' \
  || { diag sil >&2; gate_fail "sil: the diagnostic does not name the silenced pass (dce) as the first offending event"; }
# The same without a ledger path.
refused sil.nol "${X}" SOUNIO_LOSS_LEDGER_SILENCE_PASS=11 -- build "${C04}" --target native -o "${X}" -O --max-loss=loss-free
nothing_left sil.nol "${X}" "${X}.pharos-tmp"
# A refused compilation leaves neither file, whatever was there before. The
# pair planted here is a real one (an admitted ELF and its ledger): left in
# place it would still verify as ADMITTED after the refusal.
plant_pair() {  # which: elf | ledger | both
  rm -f "${X}" "${L}"
  case "$1" in
    elf)    cp "${TMP}/c04.eq.elf" "${X}" ;;
    ledger) cp "${TMP}/c04.eq.ledger" "${L}" ;;
    both)   cp "${TMP}/c04.eq.elf" "${X}"; cp "${TMP}/c04.eq.ledger" "${L}" ;;
  esac
}
for which in elf ledger both; do
  plant_pair "${which}"
  refused "sil.old.${which}" "${X}" SOUNIO_LOSS_LEDGER_SILENCE_PASS=11 -- build "${C04}" --target native -o "${X}" -O --max-loss=loss-free --emit-loss-ledger "${L}"
  nothing_left "sil.old.${which}" "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
done
# With a budget and no ledger path, the old ELF goes; a file the command line
# does not name is not touched.
plant_pair both
refused sil.old.nol "${X}" SOUNIO_LOSS_LEDGER_SILENCE_PASS=11 -- build "${C04}" --target native -o "${X}" -O --max-loss=loss-free
nothing_left sil.old.nol "${X}" "${X}.pharos-tmp"
cmp -s "${L}" "${TMP}/c04.eq.ledger" || gate_fail "sil.old.nol: a file that is not named on the command line was changed"
# A compilation that fails for another reason after the command line was
# accepted leaves neither file either.
cat > "${TMP}/typeerr.sio" <<'EOF'
fn main() -> i64 with IO {
    let x: i64 = 1.5
    0
}
EOF
plant_pair both
raw typeerr -- build "${TMP}/typeerr.sio" --target native -o "${X}" --emit-loss-ledger "${L}" --max-loss=loss-free
sounio_classify_compile "${RC}" "${TMP}/typeerr.log" "${X}"
[[ "${SOUNIO_CC_CLASS}" == "REFUSED" ]] || gate_fail "typeerr: expected the type error to be refused, got $(sounio_refusal_reason)"
nothing_left typeerr "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
# A usage error touches nothing: bytes and modes stay.
plant_pair both
chmod 640 "${X}"; chmod 600 "${L}"
usage_error sil.usage "" "bogus" build "${C04}" --target native -o "${X}" -O --max-loss=bogus --emit-loss-ledger "${L}"
cmp -s "${X}" "${TMP}/c04.eq.elf" && cmp -s "${L}" "${TMP}/c04.eq.ledger" && [[ "$(stat -c %a "${X}")" == "640" && "$(stat -c %a "${L}")" == "600" ]] \
  || gate_fail "sil.usage: a usage error changed a file at the output or ledger path"
rm -f "${X}" "${L}"

# --- 4. unaccounted-silence admits it -------------------------------------------------

admitted sil.adm "${X}" SOUNIO_LOSS_LEDGER_SILENCE_PASS=11 -- build "${C04}" --target native -o "${X}" -O \
  --max-loss=unaccounted-silence --emit-loss-ledger "${L}"
cmp -s "${X}" "${TMP}/c04.plain.elf" || gate_fail "sil.adm: silencing a reporter changed the ELF"
[[ "$(verdict "${L}")" == $'verdict\tunaccounted-silence\t0\tbasis=census\tbudget=unaccounted-silence\tADMITTED' ]] \
  || gate_fail "sil.adm: verdict line is '$(verdict "${L}")'"
rm -f "${X}" "${L}"

# --- 5. Real losses -------------------------------------------------------------------

cat > "${TMP}/f32.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div {
    let big: f64 = 16777217.0
    let n: f32 = big as f32
    let back: f64 = n as f64
    print_int(f64_to_bits(back) as i64)
    print("\n")
    0
}
EOF
admitted f32.plain "${TMP}/f32.plain.elf" -- build "${TMP}/f32.sio" --target native -o "${TMP}/f32.plain.elf" --max-loss=rounding-shift
X="${TMP}/f32.elf"; L="${TMP}/f32.ledger"
refused f32 "${X}" -- build "${TMP}/f32.sio" --target native -o "${X}" --max-loss=loss-free --emit-loss-ledger "${L}"
nothing_left f32 "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
[[ "$(diag f32)" == "error[${CODE}]: loss budget exceeded: composed rounding-shift, budget loss-free; first offending event pass=f32_carried_as_f64 fn=-1 site=-1" ]] \
  || { diag f32 >&2; gate_fail "f32: unexpected diagnostic"; }
admitted f32.pd "${X}" -- build "${TMP}/f32.sio" --target native -o "${X}" --max-loss=precision-demotion:24 --emit-loss-ledger "${L}"
[[ "$(verdict "${L}")" == $'verdict\trounding-shift\t53\tbasis=census\tbudget=precision-demotion:24\tADMITTED' ]] \
  || gate_fail "f32.pd: verdict line is '$(verdict "${L}")'"
cmp -s "${X}" "${TMP}/f32.plain.elf" || gate_fail "f32.pd: the ELF differs between two admitted builds"
rm -f "${X}" "${L}"

# f32 declared, never cast to f32: the same loss, the same refusal.
cat > "${TMP}/f32decl.sio" <<'EOF'
fn narrow(x: f32) -> f32 { x }

struct P { a: f32 }

fn main() -> i64 with IO, Mut, Panic, Div {
    let x: f32 = 0.1
    let y: f32 = narrow(0.1)
    let s: f32 = x + x + y
    let p = P { a: 0.1 }
    print_int(f64_to_bits((s as f64) + (p.a as f64)) as i64)
    print("\n")
    0
}
EOF
X="${TMP}/f32decl.elf"; L="${TMP}/f32decl.ledger"
refused f32decl "${X}" -- build "${TMP}/f32decl.sio" --target native -o "${X}" --max-loss=loss-free --emit-loss-ledger "${L}"
nothing_left f32decl "${X}" "${L}"
diag f32decl | grep -q 'composed rounding-shift, budget loss-free; first offending event pass=f32_carried_as_f64 fn=-1 site=-1$' \
  || { diag f32decl >&2; gate_fail "f32decl: unexpected diagnostic"; }
admitted f32decl.adm "${X}" -- build "${TMP}/f32decl.sio" --target native -o "${X}" --max-loss=rounding-shift
rm -f "${X}"

# A float `b + a` merged into an earlier `a + b` by the common-subexpression
# pass: the bits of a NaN result change, and the ledger says so.
C13=tests/pharos_live/corpus/c13_nan_payload_commute.sio
require_file "${C13}"
X="${TMP}/c13.elf"; L="${TMP}/c13.ledger"
refused c13 "${X}" -- build "${C13}" --target native -o "${X}" -O --max-loss=loss-free --emit-loss-ledger "${L}"
nothing_left c13 "${X}" "${L}"
diag c13 | grep -qE 'composed rounding-shift, budget loss-free; first offending event pass=cse fn=[0-9]+ site=[0-9]+$' \
  || { diag c13 >&2; gate_fail "c13: the diagnostic does not name cse with its site"; }
admitted c13.adm "${X}" -- build "${C13}" --target native -o "${X}" -O --max-loss=rounding-shift --emit-loss-ledger "${L}"
[[ "$(verdict "${L}" | cut -f2,5)" == $'rounding-shift\tbudget=rounding-shift' ]] || gate_fail "c13.adm: verdict line is '$(verdict "${L}")'"
# Without -O the merge does not happen and the program is within loss-free.
admitted c13.noopt "${TMP}/c13.noopt.elf" -- build "${C13}" --target native -o "${TMP}/c13.noopt.elf" --max-loss=loss-free
rm -f "${X}" "${L}"

X="${TMP}/fix.elf"; L="${TMP}/fix.ledger"
refused fix "${X}" SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1 -- build "${FIX}" --target native -o "${X}" -O --max-loss=rounding-shift --emit-loss-ledger "${L}"
nothing_left fix "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
diag fix | grep -qE 'composed reassociation, budget rounding-shift; first offending event pass=integral_center fn=[0-9]+ site=[0-9]+$' \
  || { diag fix >&2; gate_fail "fix: the diagnostic does not name integral_center with its site"; }
admitted fix.adm "${X}" SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1 -- build "${FIX}" --target native -o "${X}" -O --max-loss=reassociation --emit-loss-ledger "${L}"
[[ "$(verdict "${L}" | cut -f2,5)" == $'reassociation\tbudget=reassociation' ]] || gate_fail "fix.adm: verdict line is '$(verdict "${L}")'"
# Without the research variable the same program is within loss-free.
admitted fix.off "${TMP}/fix.off.elf" -- build "${FIX}" --target native -o "${TMP}/fix.off.elf" -O --max-loss=loss-free
rm -f "${X}" "${L}"

# --- 6. Usage errors (Review Focus 2) ---------------------------------------------------

X="${TMP}/u.elf"
usage_error u.bogus "${X}" "bogus" build "${C01}" --target native -o "${X}" --max-loss=bogus
usage_error u.bogus.sp "${X}" "bogus" build "${C01}" --target native -o "${X}" --max-loss bogus
usage_error u.empty "${X}" "--max-loss" build "${C01}" --target native -o "${X}" --max-loss=
usage_error u.novalue "${X}" "--max-loss" build "${C01}" --target native -o "${X}" --max-loss
usage_error u.pd0 "${X}" "precision-demotion:0" build "${C01}" --target native -o "${X}" --max-loss=precision-demotion:0
usage_error u.pd114 "${X}" "precision-demotion:114" build "${C01}" --target native -o "${X}" --max-loss=precision-demotion:114
usage_error u.pdbare "${X}" "precision-demotion" build "${C01}" --target native -o "${X}" --max-loss=precision-demotion
usage_error u.caps "${X}" "Loss-Free" build "${C01}" --target native -o "${X}" --max-loss=Loss-Free
usage_error u.misspelt "${X}" "--max-losses" build "${C01}" --target native -o "${X}" --max-losses=loss-free
usage_error u.twice "${X}" "--max-loss" build "${C01}" --target native -o "${X}" --max-loss=loss-free --max-loss=reassociation
usage_error u.verbless "${X}" "build" "${C01}" -o "${X}" --max-loss=loss-free
usage_error u.check "" "build" check "${C01}" --max-loss=loss-free
nothing_left usage "${X}" "${X}.pharos-tmp"

# --- 7. Overflow (Review Focus 3) ---------------------------------------------------------

# An overflowed ledger is not a budget decision. Its first line says what
# happened to the ledger, which structure overflowed and its capacity; it does
# not say "budget exceeded" (a real overflow used to read "loss budget
# exceeded: composed unaccounted-silence, budget none").
X="${TMP}/ovf.elf"; L="${TMP}/ovf.ledger"
REFUSAL_RE="^error\\[${CODE}\\]: the loss ledger overflowed its capacity of 1 event\\(s\\); the ledger is incomplete and the compilation is refused\$"
refused ovf "${X}" SOUNIO_LOSS_LEDGER_TEST_CAPACITY=1 -- build "${C04}" --target native -o "${X}" -O --max-loss=unaccounted-silence --emit-loss-ledger "${L}"
nothing_left ovf "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
refused ovf.nobudget "${X}" SOUNIO_LOSS_LEDGER_TEST_CAPACITY=1 -- build "${C04}" --target native -o "${X}" -O --emit-loss-ledger "${L}"
nothing_left ovf.nobudget "${X}" "${L}" "${X}.pharos-tmp" "${L}.pharos-tmp"
for t in ovf ovf.nobudget; do
  if grep -qE 'budget exceeded|budget none' "${TMP}/${t}.log"; then
    grep -n "${CODE}" "${TMP}/${t}.log" >&2
    gate_fail "${t}: an overflow is reported as a budget decision"
  fi
done
REFUSAL_RE="${DIAG_RE}"
# The capacity variable does nothing when nothing is recorded, and a capacity
# that is large enough changes nothing.
admitted ovf.off "${TMP}/ovf.off.elf" SOUNIO_LOSS_LEDGER_TEST_CAPACITY=1 -- build "${C04}" --target native -o "${TMP}/ovf.off.elf" -O
cmp -s "${TMP}/ovf.off.elf" "${TMP}/c04.plain.elf" || gate_fail "ovf.off: the capacity variable changed an unrecorded build"
admitted ovf.big "${X}" SOUNIO_LOSS_LEDGER_TEST_CAPACITY=65536 -- build "${C04}" --target native -o "${X}" -O --max-loss=loss-free --emit-loss-ledger "${L}"
cmp -s "${L}" "${TMP}/c04.eq.ledger" || gate_fail "ovf.big: the full capacity gave a different ledger"
rm -f "${X}" "${L}"

# --- 8. Wrapper -------------------------------------------------------------------------

wrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc compile "${C01}" -o "${TMP}/w.elf" --max-loss=loss-free --emit-loss-ledger "${TMP}/w.ledger" \
  > "${TMP}/w.log" 2>&1 || wrc=$?
[[ "${wrc}" -eq 0 && -s "${TMP}/w.elf" ]] || { tail -8 "${TMP}/w.log" >&2; gate_fail "wrapper: bin/souc compile --max-loss=loss-free exited ${wrc}"; }
[[ "$(verdict "${TMP}/w.ledger")" == $'verdict\tloss-free\t53\tbasis=census\tbudget=loss-free\tADMITTED' ]] \
  || gate_fail "wrapper: verdict line is '$(verdict "${TMP}/w.ledger")'"
wrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc compile "${C01}" -o "${TMP}/w2.elf" --max-loss reassociation > "${TMP}/w2.log" 2>&1 || wrc=$?
[[ "${wrc}" -eq 0 && -s "${TMP}/w2.elf" ]] || { tail -8 "${TMP}/w2.log" >&2; gate_fail "wrapper: '--max-loss <grade>' exited ${wrc}"; }
wrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc compile "${TMP}/f32.sio" -o "${TMP}/w3.elf" --max-loss=loss-free > "${TMP}/w3.log" 2>&1 || wrc=$?
sounio_classify_compile "${wrc}" "${TMP}/w3.log" "${TMP}/w3.elf"
[[ "${SOUNIO_CC_CLASS}" == "REFUSED" && "${wrc}" -eq 1 ]] || gate_fail "wrapper: expected the budget refusal to pass through with exit 1, got $(sounio_refusal_reason)"
grep -qE "${DIAG_RE}" "${TMP}/w3.log" || gate_fail "wrapper: the ${CODE} line is missing from the wrapper's output"
wrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc compile "${C01}" -o "${TMP}/w4.elf" --max-loss=bogus > "${TMP}/w4.log" 2>&1 || wrc=$?
[[ "${wrc}" -ne 0 && ! -e "${TMP}/w4.elf" ]] || gate_fail "wrapper: --max-loss=bogus was accepted"

echo "PHAROS_LIVE_REFUSAL_GATE_OK code=${CODE} admitted=15 refused=13 usage_errors=13 old_files_removed=5 madaros=${MADAROS}"
gate_pass "pharos_live_refusal_gate"
