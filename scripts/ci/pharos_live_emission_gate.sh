#!/usr/bin/env bash
# Pharos Live emission gate (Task 5).
#
# `madaros build SRC -o ELF --emit-loss-ledger LEDGER` writes a sidecar that
# describes the compilation and names the ELF by its SHA-256. This gate checks:
#
#   1. the sidecar exists, is schema 2, and its elf_sha256 is the digest of the
#      ELF on disk; the ELF is byte-identical to the one built without the flag
#      and has mode 755;
#   2. without -O: exactly the stages 100, 110, 130 with basis census, no stage
#      120, no event line, and a verdict whose basis is not `event`
#      (Review Focus 4);
#   3. with -O: stage 120 has basis event, and two runs give identical ledgers;
#   4. usage errors stop before anything is compiled and leave nothing behind:
#      a ledger path that cannot be created, a ledger path that is the output
#      path (by name or through another spelling of it), a misspelt flag, a
#      flag without its value, the flag given twice (Review Focus 1);
#   5. a failed compilation leaves no ledger;
#   6. recording bypasses the module-IR cache and the native-code cache: after
#      an ordinary build has warmed both, a recording build writes the same
#      ledger as a build with no cache, and does not touch the cache directory
#      (Review Focus 5);
#   7. the three lowering events: the type f32 carried as f64 (111,
#      rounding-shift; here through an `as f32` cast, in section 12 through
#      declarations with no cast), a
#      Knowledge binary operation (112) and a Knowledge constructor with a
#      provenance argument (113), both provenance-collapse; the grade of stage
#      110 is the composition of its events;
#   8. the flag is forwarded by bin/souc compile, and refused outside the
#      `build` verb with a message that names `build`;
#   9. the temporary variable SOUNIO_LOSS_LEDGER_DEBUG is gone;
#  10. the literal section (Task 7): every float literal is counted once,
#      although the compiler parses a file more than once; an inexact literal
#      (`0.1`) and an undetermined one (more digits than the classifier holds,
#      a hex-float) are listed with file, line and column; a program whose only
#      float literals are `0.5` and `2.0` lists none; a literal of an imported
#      module is listed with that module's file; two runs give the same
#      section, and so does a recording build that hits the typecheck-clean
#      cache (step 6); tools/pharos/pharos_ledger.sio accepts the ledgers;
#  11. the literal census: a float literal is counted wherever the parser
#      converts one, not only in an expression -- a refinement bound (first and
#      second), a Knowledge epsilon (`epsilon` and the glyph), an ontology
#      property bound, the three numbers of a study, a `require` threshold, an
#      audit metric; and the parser sources still have the float-literal sites
#      this gate knows, so that a new consumer cannot appear unnoticed.
#
#  12. findings of the independent review of 2027-01-01: every f32 declaration
#      reports event 111, not only `as f32`; arguments after `--` are the
#      program's and are not read as ledger options; the ledger path is not
#      the source file; while recording, an existing output or ledger path
#      must be a regular file (no symbolic link, no device); the recorded ELF
#      honours the umask; stale .pharos-tmp files are not reused; the launcher
#      refuses a ledger option for a compiler binary that would ignore it, for
#      the legacy engine and for `run`, applies the path rules before it
#      removes anything, and leaves no old ledger behind a failed build.
#
# Usage: bash scripts/ci/pharos_live_emission_gate.sh [--madaros PATH]
# PATH is a raw Madaros binary (bin/madaros refuses -O, bin/madaros:682).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
. "${SCRIPT_DIR}/../lib/classify_compile.sh"
gate_name "pharos_live_emission_gate"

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
unset SOUNIO_MODULE_IR_CACHE_DIR SOUNIO_NATIVE_CODE_CACHE_DIR SOUNIO_LOSS_LEDGER_DEBUG \
      SOUNIO_LOSS_LEDGER_SILENCE_PASS SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER || true
ulimit -S -s unlimited 2>/dev/null || true

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# raw TAG ARGS...  -> runs the raw binary; RC holds its exit status, the log is
# ${TMP}/TAG.log. Never fails the gate by itself.
RC=0
raw() {
  local tag="$1"; shift
  RC=0
  timeout 300 "${MADAROS}" "$@" >"${TMP}/${tag}.log" 2>&1 || RC=$?
}

# ok_build TAG SRC ELF ARGS... -> the build must succeed and leave an ELF.
ok_build() {
  local tag="$1" src="$2" elf="$3"; shift 3
  rm -f "${elf}"
  raw "${tag}" build "${src}" --target native -o "${elf}" "$@"
  if [[ "${RC}" -ne 0 ]]; then
    tail -20 "${TMP}/${tag}.log" >&2
    gate_fail "${tag}: build failed (exit ${RC}): build ${src} $*"
  fi
  [[ -s "${elf}" ]] || gate_fail "${tag}: no ELF at ${elf}"
  [[ "$(head -c4 "${elf}" | od -An -tx1 | tr -d ' \n')" == "7f454c46" ]] || gate_fail "${tag}: not an ELF: ${elf}"
}

# usage_error TAG OUT MARKER ARGS... -> the invocation must be refused with a
# diagnostic (not a crash, not a timeout), exit 1..123, and leave no OUT.
usage_error() {
  local tag="$1" out="$2" marker="$3"; shift 3
  raw "${tag}" "$@"
  sounio_classify_compile "${RC}" "${TMP}/${tag}.log" "${out}"
  if [[ "${SOUNIO_CC_CLASS}" != "REFUSED" ]]; then
    tail -8 "${TMP}/${tag}.log" >&2
    gate_fail "${tag}: expected a refusal, got $(sounio_refusal_reason): $*"
  fi
  grep -qF -- "${marker}" "${TMP}/${tag}.log" \
    || { tail -8 "${TMP}/${tag}.log" >&2; gate_fail "${tag}: the refusal does not say '${marker}'"; }
  # Nothing may have been compiled: the type checker and the lowering never ran.
  if grep -qE 'imported_compile: lower_begin|Merged IR: ' "${TMP}/${tag}.log"; then
    gate_fail "${tag}: the compiler started compiling before it refused the command line"
  fi
}

field() { awk -F'\t' -v k="$1" '$1==k {print $2; exit}' "$2"; }
stages() { awk -F'\t' '$1=="stage"' "$1"; }
events() { awk -F'\t' '$1=="event"' "$1"; }
# The literal section: the `literal` lines and the `literals` line, in order.
literal_section() { awk -F'\t' '$1=="literal" || $1=="literals"' "$1"; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# bound LEDGER ELF TAG -> header lines and the ELF binding.
bound() {
  local L="$1" X="$2" tag="$3"
  [[ -s "${L}" ]] || gate_fail "${tag}: no ledger written at ${L}"
  [[ "$(sed -n 1p "${L}")" == $'pharos-ledger\t2' ]] || gate_fail "${tag}: line 1 is not 'pharos-ledger<TAB>2'"
  [[ "$(sed -n 2p "${L}")" == $'compiler\t'"${VERSION}" ]] \
    || gate_fail "${tag}: compiler line is '$(sed -n 2p "${L}")', --version prints '${VERSION}'"
  [[ "$(sed -n 4p "${L}")" == $'cache\tbypassed' ]] || gate_fail "${tag}: line 4 is not 'cache<TAB>bypassed'"
  local want got
  want="$(sha_of "${X}")"
  got="$(field elf_sha256 "${L}")"
  [[ "${got}" == "${want}" ]] || gate_fail "${tag}: elf_sha256 is ${got}, sha256sum of the ELF is ${want}"
  [[ "$(stat -c %a "${X}")" == "755" ]] || gate_fail "${tag}: the ELF has mode $(stat -c %a "${X}"), expected 755"
  grep -qE $'^literals\texact=[0-9]+\tinexact=[0-9]+\tundetermined=[0-9]+\tlisted=[0-9]+$' "${L}" \
    || gate_fail "${tag}: no well-formed literals line"
  [[ "$(tail -c1 "${L}" | od -An -tx1 | tr -d ' ')" == "0a" ]] || gate_fail "${tag}: the ledger does not end in a newline"
  [[ "$(tail -n1 "${L}" | cut -f1,6)" == $'verdict\tADMITTED' ]] || gate_fail "${tag}: last line is not an ADMITTED verdict"
}

VERSION="$("${MADAROS}" --version 2>/dev/null | sed -n 1p)"
[[ -n "${VERSION}" ]] || gate_fail "the compiler prints no version line"

C01=tests/pharos_live/corpus/c01_cancellation.sio
C04=tests/pharos_live/corpus/c04_div_const.sio
require_file "${C01}"
require_file "${C04}"

# --- 1, 2. Without -O ----------------------------------------------------------

ok_build c01.plain "${C01}" "${TMP}/c01.plain.elf"
ok_build c01.rec "${C01}" "${TMP}/c01.elf" --emit-loss-ledger "${TMP}/c01.ledger"
L="${TMP}/c01.ledger"
bound "${L}" "${TMP}/c01.elf" c01
cmp -s "${TMP}/c01.elf" "${TMP}/c01.plain.elf" || gate_fail "c01: the ELF differs when --emit-loss-ledger is given"
[[ "$(sed -n 3p "${L}")" == $'optimize\t0' ]] || gate_fail "c01: line 3 is not 'optimize<TAB>0'"
want_stages=$'stage\t100\tfrontend\tcensus\tloss-free\t53\nstage\t110\tlowering\tcensus\tloss-free\t53\nstage\t130\tcodegen\tcensus\tloss-free\t53'
[[ "$(stages "${L}")" == "${want_stages}" ]] \
  || { stages "${L}" >&2; gate_fail "c01: without -O the stage lines must be exactly 100, 110, 130 with basis census"; }
[[ -z "$(events "${L}")" ]] || gate_fail "c01: event lines in a build without -O and without a lowering event"
[[ "$(tail -n1 "${L}")" == $'verdict\tloss-free\t53\tbasis=census\tbudget=none\tADMITTED' ]] \
  || gate_fail "c01: verdict line is '$(tail -n1 "${L}")'"
[[ ! -e "${TMP}/c01.elf.pharos-tmp" && ! -e "${L}.pharos-tmp" ]] || gate_fail "c01: a temporary file was left behind"

# A program small enough for the backend's buffered writer, which leaves mode
# 644 (measured 2027-01-01: 8,648 bytes). Recorded, it must still end at 755,
# with the same bytes.
printf 'fn main() -> i64 {\n    0\n}\n' > "${TMP}/tiny.sio"
ok_build tiny.plain "${TMP}/tiny.sio" "${TMP}/tiny.plain.elf"
ok_build tiny.rec "${TMP}/tiny.sio" "${TMP}/tiny.elf" --emit-loss-ledger "${TMP}/tiny.ledger"
bound "${TMP}/tiny.ledger" "${TMP}/tiny.elf" tiny
cmp -s "${TMP}/tiny.elf" "${TMP}/tiny.plain.elf" || gate_fail "tiny: the ELF differs when --emit-loss-ledger is given"
TINY_PLAIN_MODE="$(stat -c %a "${TMP}/tiny.plain.elf")"

# --- 3. With -O ----------------------------------------------------------------

ok_build c04.plain "${C04}" "${TMP}/c04.plain.elf" -O
ok_build c04.rec "${C04}" "${TMP}/c04.elf" -O --emit-loss-ledger "${TMP}/c04.ledger"
L="${TMP}/c04.ledger"
bound "${L}" "${TMP}/c04.elf" c04
cmp -s "${TMP}/c04.elf" "${TMP}/c04.plain.elf" || gate_fail "c04: the -O ELF differs when --emit-loss-ledger is given"
[[ "$(sed -n 3p "${L}")" == $'optimize\t1' ]] || gate_fail "c04: line 3 is not 'optimize<TAB>1'"
[[ "$(stages "${L}" | cut -f2 | tr '\n' ' ')" == "100 110 120 130 " ]] || gate_fail "c04: with -O the stages must be 100 110 120 130"
[[ "$(stages "${L}" | awk -F'\t' '$2==120 {print $3 "\t" $4}')" == $'optimizer\tevent' ]] \
  || gate_fail "c04: stage 120 is not 'optimizer' with basis event"
[[ -n "$(events "${L}")" ]] || gate_fail "c04: no event line under -O"
[[ "$(tail -n1 "${L}" | cut -f4)" == "basis=census" ]] || gate_fail "c04: verdict basis must be the weakest stage basis (census)"
ok_build c04.again "${C04}" "${TMP}/c04.again.elf" -O --emit-loss-ledger "${TMP}/c04.again.ledger"
cmp -s "${L}" "${TMP}/c04.again.ledger" || gate_fail "c04: two runs gave different ledgers"
# The flag before the source and the output as a second positional.
ok_build c04.order "${C04}" "${TMP}/c04.order.elf" -O
rm -f "${TMP}/c04.order.elf"
raw c04.order2 build --emit-loss-ledger "${TMP}/c04.order.ledger" "${C04}" "${TMP}/c04.order.elf" --target native -O
[[ "${RC}" -eq 0 && -s "${TMP}/c04.order.elf" ]] \
  || { tail -8 "${TMP}/c04.order2.log" >&2; gate_fail "c04: 'build --emit-loss-ledger L SRC OUT' did not write OUT (exit ${RC})"; }
[[ "$(field elf_sha256 "${TMP}/c04.order.ledger")" == "$(sha_of "${TMP}/c04.order.elf")" ]] \
  || gate_fail "c04: with the flag first, the ledger does not name the ELF"
cmp -s "${TMP}/c04.order.elf" "${TMP}/c04.plain.elf" || gate_fail "c04: with the flag first, the ELF differs"

# --- 4. Usage errors (Review Focus 1) -------------------------------------------

X="${TMP}/rf1.elf"
usage_error rf1.nodir "${X}" "--emit-loss-ledger" build "${C01}" --target native -o "${X}" --emit-loss-ledger "/nonexistent-dir-pharos/l"
[[ ! -e "${X}" ]] || gate_fail "rf1.nodir: an ELF exists after a usage error"
usage_error rf1.same "${X}" "--emit-loss-ledger" build "${C01}" --target native -o "${X}" --emit-loss-ledger "${X}"
[[ ! -e "${X}" ]] || gate_fail "rf1.same: an ELF exists after a usage error"
usage_error rf1.alias "${X}" "--emit-loss-ledger" build "${C01}" --target native -o "${X}" --emit-loss-ledger "${TMP}/./rf1.elf"
[[ ! -e "${X}" ]] || gate_fail "rf1.alias: an ELF exists after a usage error"
mkdir "${TMP}/adir"
usage_error rf1.isdir "${X}" "--emit-loss-ledger" build "${C01}" --target native -o "${X}" --emit-loss-ledger "${TMP}/adir"
[[ -d "${TMP}/adir" && -z "$(ls -A "${TMP}/adir")" ]] || gate_fail "rf1.isdir: the directory given as ledger path was changed"
usage_error rf1.novalue "${X}" "--emit-loss-ledger" build "${C01}" --target native -o "${X}" --emit-loss-ledger
usage_error rf1.misspelt "${X}" "--emit-loss-ledgers" build "${C01}" --target native -o "${X}" --emit-loss-ledgers "${TMP}/rf1.ledger"
usage_error rf1.equals "${X}" "--emit-loss-ledger=" build "${C01}" --target native -o "${X}" "--emit-loss-ledger=${TMP}/rf1.ledger"
usage_error rf1.twice "${X}" "--emit-loss-ledger" build "${C01}" --target native -o "${X}" --emit-loss-ledger "${TMP}/rf1.a" --emit-loss-ledger "${TMP}/rf1.b"
[[ ! -e "${X}" && ! -e "${TMP}/rf1.ledger" && ! -e "${TMP}/rf1.a" && ! -e "${TMP}/rf1.b" ]] \
  || gate_fail "rf1: a usage error left a file behind"
# An existing output and an existing ledger survive a usage error unchanged.
printf 'old elf\n' > "${TMP}/keep.elf"; chmod 640 "${TMP}/keep.elf"
usage_error rf1.keep "" "--emit-loss-ledger" build "${C01}" --target native -o "${TMP}/keep.elf" --emit-loss-ledger "/nonexistent-dir-pharos/l"
[[ "$(cat "${TMP}/keep.elf")" == "old elf" && "$(stat -c %a "${TMP}/keep.elf")" == "640" ]] \
  || gate_fail "rf1.keep: a usage error changed the file at the output path"

# --- 5. A failed compilation leaves no ledger ------------------------------------

cat > "${TMP}/bad.sio" <<'EOF'
fn main() -> i64 with IO {
    let x: i64 = 1.5
    0
}
EOF
raw bad build "${TMP}/bad.sio" --target native -o "${TMP}/bad.elf" --emit-loss-ledger "${TMP}/bad.ledger"
sounio_classify_compile "${RC}" "${TMP}/bad.log" "${TMP}/bad.elf"
[[ "${SOUNIO_CC_CLASS}" == "REFUSED" ]] || gate_fail "bad: expected the type error to be refused, got $(sounio_refusal_reason)"
[[ ! -e "${TMP}/bad.ledger" && ! -e "${TMP}/bad.elf" && ! -e "${TMP}/bad.elf.pharos-tmp" && ! -e "${TMP}/bad.ledger.pharos-tmp" ]] \
  || gate_fail "bad: a refused compilation left a ledger, an ELF or a temporary file"

# --- 7. Lowering events -----------------------------------------------------------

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
cat > "${TMP}/kadd.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div, Epistemic {
    let a = measure(72.0, uncertainty: 0.6)
    let b = measure(1.5, uncertainty: 0.2)
    let c = a + b
    print_int(f64_to_bits(c.value) as i64)
    print("\n")
    0
}
EOF
cat > "${TMP}/kctor.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div, Epistemic {
    let k: Knowledge[f64] = Knowledge(12.5, ε=0.65, prov="src")
    print_int(f64_to_bits(k.value) as i64)
    print("\n")
    0
}
EOF

# lowering_event TAG PASS NAME GRADE BITS
lowering_event() {
  local tag="$1" pass="$2" pname="$3" grade="$4" bits="$5"
  ok_build "${tag}.plain" "${TMP}/${tag}.sio" "${TMP}/${tag}.plain.elf"
  ok_build "${tag}.rec" "${TMP}/${tag}.sio" "${TMP}/${tag}.elf" --emit-loss-ledger "${TMP}/${tag}.ledger"
  local L="${TMP}/${tag}.ledger"
  bound "${L}" "${TMP}/${tag}.elf" "${tag}"
  cmp -s "${TMP}/${tag}.elf" "${TMP}/${tag}.plain.elf" || gate_fail "${tag}: the ELF differs when --emit-loss-ledger is given"
  local n
  n="$(events "${L}" | awk -F'\t' -v p="${pass}" -v nm="${pname}" -v g="${grade}" -v b="${bits}" \
        '$2==p && $3==nm && $6>=1 && $7==g && $8==b' | wc -l)"
  [[ "${n}" -ge 1 ]] || { cat "${L}" >&2; gate_fail "${tag}: no event ${pass} (${pname}) graded ${grade} ${bits}"; }
}

lowering_event f32 111 f32_carried_as_f64 rounding-shift 53
[[ "$(stages "${TMP}/f32.ledger" | awk -F'\t' '$2==110 {print $4 "\t" $5 "\t" $6}')" == $'census\trounding-shift\t53' ]] \
  || { stages "${TMP}/f32.ledger" >&2; gate_fail "f32: stage 110 must be census, rounding-shift, 53"; }
[[ "$(tail -n1 "${TMP}/f32.ledger")" == $'verdict\trounding-shift\t53\tbasis=census\tbudget=none\tADMITTED' ]] \
  || gate_fail "f32: verdict line is '$(tail -n1 "${TMP}/f32.ledger")'"
# The event describes a real loss: the program asked for binary32 rounding of
# 16777217.0 and prints the bits of 16777217.0, not of 16777216.0.
chmod +x "${TMP}/f32.elf"
[[ "$("${TMP}/f32.elf")" == "4715268810125344768" ]] \
  || gate_fail "f32: the program no longer prints the unrounded bits; the event 111 may be stale"

lowering_event kadd 112 knowledge_binop_provenance_dropped provenance-collapse 0
[[ "$(stages "${TMP}/kadd.ledger" | awk -F'\t' '$2==110 {print $5 "\t" $6}')" == $'provenance-collapse\t0' ]] \
  || gate_fail "kadd: stage 110 must be provenance-collapse"
lowering_event kctor 113 knowledge_ctor_prov_discarded provenance-collapse 0
[[ -z "$(events "${TMP}/kctor.ledger" | awk -F'\t' '$2==112')" ]] || gate_fail "kctor: an event 112 without a Knowledge binary operation"

# --- 6. Caches (Review Focus 5) ---------------------------------------------------

mkdir -p "${TMP}/two" "${TMP}/cache"
cat > "${TMP}/two/twomod_helper.sio" <<'EOF'
pub fn narrow(x: f64) -> f64 {
    let y: f32 = x as f32
    y as f64
}

pub fn scale(x: f64) -> f64 { x * 2.0 + 0.1 }
EOF
cat > "${TMP}/two/twomod.sio" <<'EOF'
use twomod_helper::{narrow, scale}

fn main() -> i64 with IO, Mut, Panic, Div {
    let a: f64 = scale(narrow(16777217.0))
    let b: f32 = a as f32
    print_int(f64_to_bits(b as f64) as i64)
    print("\n")
    0
}
EOF
TWO="${TMP}/two/twomod.sio"
# Reference: no cache anywhere.
ok_build two.ref "${TWO}" "${TMP}/two.ref.elf" -O --emit-loss-ledger "${TMP}/two.ref.ledger"
bound "${TMP}/two.ref.ledger" "${TMP}/two.ref.elf" two.ref
[[ -n "$(events "${TMP}/two.ref.ledger" | awk -F'\t' '$2>=1 && $2<=13')" ]] || gate_fail "two.ref: no optimiser event in a two-module -O build"
n111="$(events "${TMP}/two.ref.ledger" | awk -F'\t' '$2==111 {s+=$6} END{print s+0}')"
[[ "${n111}" -ge 2 ]] || gate_fail "two.ref: expected the two f32 casts (one per module) as events 111, counted ${n111}"
ok_build two.again "${TWO}" "${TMP}/two.again.elf" -O --emit-loss-ledger "${TMP}/two.again.ledger"
cmp -s "${TMP}/two.ref.ledger" "${TMP}/two.again.ledger" || gate_fail "two: two consecutive runs gave different ledgers"
# Warm both caches with ordinary builds (twice: the second one is served).
export SOUNIO_MODULE_IR_CACHE_DIR="${TMP}/cache" SOUNIO_NATIVE_CODE_CACHE_DIR="${TMP}/cache"
ok_build two.warm1 "${TWO}" "${TMP}/two.warm1.elf" -O
ok_build two.warm2 "${TWO}" "${TMP}/two.warm2.elf" -O
[[ -n "$(find "${TMP}/cache" -type f | head -n1)" ]] || gate_fail "two: the ordinary builds wrote nothing to the cache directory; the bypass is not tested"
grep -qE 'module_ir_cache: hit|module_ir_cache hits=[1-9]|native_code_cache.*hits=[1-9]|hit mode=' "${TMP}/two.warm2.log" \
  || echo "note: the second ordinary build reports no cache hit in its log" >&2
cache_before="$(cd "${TMP}/cache" && find . -type f -exec sha256sum {} + | LC_ALL=C sort)"
export SOUNIO_MODULE_IR_CACHE_TRACE=1
ok_build two.rec "${TWO}" "${TMP}/two.rec.elf" -O --emit-loss-ledger "${TMP}/two.rec.ledger"
cache_after="$(cd "${TMP}/cache" && find . -type f -exec sha256sum {} + | LC_ALL=C sort)"
unset SOUNIO_MODULE_IR_CACHE_DIR SOUNIO_NATIVE_CODE_CACHE_DIR SOUNIO_MODULE_IR_CACHE_TRACE
bound "${TMP}/two.rec.ledger" "${TMP}/two.rec.elf" two.rec
[[ -n "$(events "${TMP}/two.rec.ledger")" ]] || gate_fail "two.rec: a warm cache emptied the ledger"
cmp -s "${TMP}/two.rec.ledger" "${TMP}/two.ref.ledger" \
  || { diff "${TMP}/two.ref.ledger" "${TMP}/two.rec.ledger" >&2 || true; gate_fail "two.rec: with warm caches the ledger differs from the ledger of an uncached build"; }
cmp -s "${TMP}/two.rec.elf" "${TMP}/two.ref.elf" || gate_fail "two.rec: with warm caches the recorded ELF differs from the uncached one"
[[ "${cache_before}" == "${cache_after}" ]] || gate_fail "two.rec: a recording build changed the cache directory"
if grep -qE 'module_ir_cache: hit|hit mode=' "${TMP}/two.rec.log"; then
  gate_fail "two.rec: a recording build reports a cache hit"
fi
# The typecheck-clean cache is not bypassed: it skips a module's type check,
# not its parsing, so the literals are still noted. The comparison with
# two.ref.ledger above covers the literal section only if that cache was hit.
grep -qE 'module_tc_cache: hits=[1-9]' "${TMP}/two.rec.log" \
  || gate_fail "two.rec: the recording build did not hit the typecheck-clean cache; the literal section under that cache is not tested"

# --- 8. Wrapper and verb-less form -------------------------------------------------

rm -f "${TMP}/w.elf" "${TMP}/w.ledger"
wrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc compile "${C01}" -o "${TMP}/w.elf" --emit-loss-ledger "${TMP}/w.ledger" \
  > "${TMP}/w.log" 2>&1 || wrc=$?
[[ "${wrc}" -eq 0 ]] || { tail -8 "${TMP}/w.log" >&2; gate_fail "wrapper: bin/souc compile --emit-loss-ledger exited ${wrc}"; }
bound "${TMP}/w.ledger" "${TMP}/w.elf" wrapper
cmp -s "${TMP}/w.elf" "${TMP}/c01.plain.elf" || gate_fail "wrapper: the ELF differs from the raw build"
cmp -s "${TMP}/w.ledger" "${TMP}/c01.ledger" || gate_fail "wrapper: the ledger differs from the raw build's"
wrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc build "${C01}" -o "${TMP}/w2.elf" --emit-loss-ledger > "${TMP}/w2.log" 2>&1 || wrc=$?
[[ "${wrc}" -ne 0 && ! -e "${TMP}/w2.elf" ]] || gate_fail "wrapper: --emit-loss-ledger without a path was accepted"

usage_error verbless "${TMP}/v.elf" "build" "${C01}" -o "${TMP}/v.elf" --emit-loss-ledger "${TMP}/v.ledger"
[[ ! -e "${TMP}/v.elf" && ! -e "${TMP}/v.ledger" ]] || gate_fail "verb-less: the refused form left a file"
usage_error verb.check "" "build" check "${C01}" --emit-loss-ledger "${TMP}/v.ledger"
[[ ! -e "${TMP}/v.ledger" ]] || gate_fail "check: the refused form left a ledger"

# --- 9. The temporary variable is gone ---------------------------------------------

rm -f "${TMP}/dbg.ledger"
SOUNIO_LOSS_LEDGER_DEBUG="${TMP}/dbg.ledger" timeout 300 "${MADAROS}" build "${C01}" --target native -o "${TMP}/dbg.elf" -O \
  > "${TMP}/dbg.log" 2>&1 || gate_fail "dbg: plain -O build failed"
[[ ! -e "${TMP}/dbg.ledger" ]] || gate_fail "SOUNIO_LOSS_LEDGER_DEBUG still writes a ledger; it was to be replaced by the flag"
ok_build dbg2 "${C01}" "${TMP}/dbg2.elf" -O
cmp -s "${TMP}/dbg.elf" "${TMP}/dbg2.elf" || gate_fail "dbg: SOUNIO_LOSS_LEDGER_DEBUG changes the ELF"

# --- 10. The literal section (Task 7) ------------------------------------------------

require_file tools/pharos/pharos_ledger.sio
./bin/souc compile tools/pharos/pharos_ledger.sio -o "${TMP}/pharos_sio" > "${TMP}/checker.compile.log" 2>&1 \
  || { tail -8 "${TMP}/checker.compile.log" >&2; gate_fail "souc compile failed on tools/pharos/pharos_ledger.sio"; }
chmod +x "${TMP}/pharos_sio"

# accepted TAG LEDGER ELF -> the checker must accept the ledger for that ELF.
accepted() {
  local tag="$1" vrc=0
  "${TMP}/pharos_sio" verify-ledger "$2" "$3" > "${TMP}/${tag}.verify.out" 2>&1 || vrc=$?
  [[ "${vrc}" -eq 0 ]] \
    || { cat "${TMP}/${tag}.verify.out" >&2; gate_fail "${tag}: pharos_ledger verify-ledger exited ${vrc}"; }
}

# literals_consistent TAG LEDGER -> `listed` is the number of literal lines and
# inexact + undetermined (no ledger of this gate reaches the cap of 65536).
literals_consistent() {
  local tag="$1" L="$2" nl ni nu nlisted
  nl="$(awk -F'\t' '$1=="literal"' "${L}" | wc -l)"
  ni="$(awk -F'\t' '$1=="literals" {sub("inexact=","",$3); print $3}' "${L}")"
  nu="$(awk -F'\t' '$1=="literals" {sub("undetermined=","",$4); print $4}' "${L}")"
  nlisted="$(awk -F'\t' '$1=="literals" {sub("listed=","",$5); print $5}' "${L}")"
  [[ "${nlisted}" == "${nl}" && "$(( ni + nu ))" == "${nl}" ]] \
    || { literal_section "${L}" >&2; gate_fail "${tag}: ${nl} literal line(s), inexact=${ni} undetermined=${nu} listed=${nlisted}"; }
  [[ "$(awk -F'\t' '$1=="literal" && $2=="inexact"' "${L}" | wc -l)" == "${ni}" ]] \
    || gate_fail "${tag}: the number of inexact lines is not inexact=${ni}"
}

# c02: the position of `0.1` is read from the source, not written here.
C02=tests/pharos_live/corpus/c02_literal_fold.sio
require_file "${C02}"
ok_build c02.plain "${C02}" "${TMP}/c02.plain.elf"
ok_build c02.rec "${C02}" "${TMP}/c02.elf" --emit-loss-ledger "${TMP}/c02.ledger"
L="${TMP}/c02.ledger"
bound "${L}" "${TMP}/c02.elf" c02
cmp -s "${TMP}/c02.elf" "${TMP}/c02.plain.elf" || gate_fail "c02: the ELF differs when --emit-loss-ledger is given"
c02_line="$(grep -n -m1 -F '0.1' "${C02}" | cut -d: -f1)"
c02_col="$(awk -v n="${c02_line}" 'NR==n {print index($0, "0.1")}' "${C02}")"
[[ "${c02_line}" -ge 1 && "${c02_col}" -ge 1 ]] || gate_fail "c02: the corpus program has no 0.1"
grep -qxF "$(printf 'literal\tinexact\t%s\t%s\t%s' "${C02}" "${c02_line}" "${c02_col}")" "${L}" \
  || { literal_section "${L}" >&2; gate_fail "c02: no 'literal inexact ${C02} ${c02_line} ${c02_col}' (the position of the first 0.1)"; }
literals_consistent c02 "${L}"
# Counted once: the compiler parses this file three times (measured
# 2027-01-01), and the three counts must add up to the literals in the source.
c02_src_n="$(grep -v '^[[:space:]]*//' "${C02}" | grep -oE '[0-9]+\.[0-9]+([eE][-+]?[0-9]+)?' | wc -l)"
c02_led_n="$(awk -F'\t' '$1=="literals" {sub("exact=","",$2); sub("inexact=","",$3); sub("undetermined=","",$4); print $2+$3+$4}' "${L}")"
[[ "${c02_src_n}" -ge 2 && "${c02_led_n}" == "${c02_src_n}" ]] \
  || gate_fail "c02: the ledger counts ${c02_led_n} float literal(s), the source has ${c02_src_n}"
[[ -z "$(awk -F'\t' -v f="${C02}" '$1=="literal" && $3!=f' "${L}")" ]] || gate_fail "c02: a literal line names another file"
[[ "$(awk -F'\t' '$1=="literal" {print $4 "\t" $5}' "${L}")" == "$(awk -F'\t' '$1=="literal" {print $4 "\t" $5}' "${L}" | sort -n -k1,1 -k2,2)" ]] \
  || gate_fail "c02: the literal lines are not ordered by line, then column"
[[ "$(tail -n1 "${L}")" == $'verdict\tloss-free\t53\tbasis=census\tbudget=none\tADMITTED' ]] \
  || gate_fail "c02: inexact literals changed the verdict: '$(tail -n1 "${L}")'"
ok_build c02.again "${C02}" "${TMP}/c02.again.elf" --emit-loss-ledger "${TMP}/c02.again.ledger"
cmp -s "${L}" "${TMP}/c02.again.ledger" || gate_fail "c02: two runs gave different ledgers"
accepted c02 "${L}" "${TMP}/c02.elf"
# A loss-free budget admits inexact literals: they are reported, not graded.
ok_build c02.budget "${C02}" "${TMP}/c02.budget.elf" --max-loss=loss-free --emit-loss-ledger "${TMP}/c02.budget.ledger"
[[ "$(literal_section "${TMP}/c02.budget.ledger")" == "$(literal_section "${L}")" ]] \
  || gate_fail "c02: the literal section changes under --max-loss=loss-free"

# Only exact literals: counted, none listed.
cat > "${TMP}/exact.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div {
    let x: f64 = 0.5 * 2.0
    print_int(f64_to_bits(x) as i64)
    print("\n")
    0
}
EOF
ok_build exact.rec "${TMP}/exact.sio" "${TMP}/exact.elf" --emit-loss-ledger "${TMP}/exact.ledger"
bound "${TMP}/exact.ledger" "${TMP}/exact.elf" exact
[[ "$(literal_section "${TMP}/exact.ledger")" == $'literals\texact=2\tinexact=0\tundetermined=0\tlisted=0' ]] \
  || { literal_section "${TMP}/exact.ledger" >&2; gate_fail "exact: 0.5 and 2.0 must give exact=2, inexact=0, undetermined=0 and no literal line"; }
accepted exact "${TMP}/exact.ledger" "${TMP}/exact.elf"

# The three classes. Line 3 has more digits than an i64 significand holds,
# line 4 is a hex-float: the decimal classifier decides neither.
cat > "${TMP}/cls.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div {
    let a: f64 = 0.1
    let b: f64 = 123456789012345678901234567890.0
    let c: f64 = 0x1.8p+1
    let d: f64 = 1e22 + 1e23
    print_int(f64_to_bits(a + b + c + d) as i64)
    print("\n")
    0
}
EOF
ok_build cls.plain "${TMP}/cls.sio" "${TMP}/cls.plain.elf"
ok_build cls.rec "${TMP}/cls.sio" "${TMP}/cls.elf" --emit-loss-ledger "${TMP}/cls.ledger"
bound "${TMP}/cls.ledger" "${TMP}/cls.elf" cls
cmp -s "${TMP}/cls.elf" "${TMP}/cls.plain.elf" || gate_fail "cls: the ELF differs when --emit-loss-ledger is given"
want_cls="$(printf 'literal\tinexact\t%s\t2\t18\nliteral\tundetermined\t%s\t3\t18\nliteral\tundetermined\t%s\t4\t18\nliteral\tinexact\t%s\t5\t25\nliterals\texact=1\tinexact=2\tundetermined=2\tlisted=4' \
  "${TMP}/cls.sio" "${TMP}/cls.sio" "${TMP}/cls.sio" "${TMP}/cls.sio")"
[[ "$(literal_section "${TMP}/cls.ledger")" == "${want_cls}" ]] \
  || { literal_section "${TMP}/cls.ledger" >&2; gate_fail "cls: the literal section is not the expected one"; }
accepted cls "${TMP}/cls.ledger" "${TMP}/cls.elf"

# Two modules (built in step 6): the helper's 0.1 is listed with the helper's
# file; its 2.0 and the main file's 16777217.0 are exact.
two_col="$(awk 'NR==6 {print index($0, "0.1")}' "${TMP}/two/twomod_helper.sio")"
want_two="$(printf 'literal\tinexact\t%s\t6\t%s\nliterals\texact=2\tinexact=1\tundetermined=0\tlisted=1' "${TMP}/two/twomod_helper.sio" "${two_col}")"
[[ "$(literal_section "${TMP}/two.ref.ledger")" == "${want_two}" ]] \
  || { literal_section "${TMP}/two.ref.ledger" >&2; gate_fail "two: the literal of the imported module is not listed with that module's file"; }
[[ "$(literal_section "${TMP}/two.rec.ledger")" == "${want_two}" ]] \
  || gate_fail "two.rec: with warm caches the literal section differs"
accepted two "${TMP}/two.ref.ledger" "${TMP}/two.ref.elf"

# --- 11. The literal census ---------------------------------------------------------
#
# Parser::current() is the one place a FloatLit token is converted, and it
# notes the literal in the ledger; every consumer that reads
# `current().float_value` is covered there. This program has one inexact
# literal, with a text of its own, in each position outside an expression that
# an ordinary program can reach, in source order:
#   0.11        refinement bound                      parser/types.sio
#   0.22 0.33   refinement, first and second bound    parser/types.sio
#   0.44        Knowledge epsilon, `epsilon`          parser/types.sio
#   0.55        Knowledge epsilon, the glyph          parser/types.sio
#   0.66 0.77   ontology property bound, also negated parser/items.sio
#   0.88 0.99 0.13  study power, effect size, alpha   parser/items.sio, which
#               converts them with its own reader (study_parse_name_f64) and
#               notes them itself
#   0.17        `require` threshold of a policy       parser/items.sio
#   0.19        audit metric                          parser/items.sio
# Not reachable from a program that builds (measured 2027-01-01): the
# threshold of `Knowledge[T where { .. }]` (parser/types.sio,
# parse_knowledge_constraint) -- the checker refuses every such type with E269.
# It converts through current() like the others.
# Not conversions, and not counted: the float value of a `claim` field is kept
# as text, and the body of a `validation` item is skipped token by token.
cat > "${TMP}/sites.sio" <<'EOF'
fn keep(x: { v: f64 | v >= 0.11 }) -> f64 { x }
fn unit(x: { p: f64 | p >= 0.22 && p <= 0.33 }) -> f64 { x }
fn eps_ascii(v: Knowledge[f64, epsilon < 0.44]) -> f64 with Epistemic { v.value }
fn eps_glyph(v: Knowledge[f64, ε < 0.55]) -> f64 with Epistemic { v.value }

ontology SiteOntology {
    class Compound {
        property potency: f64 where potency > 0.66
        property shift: f64 where shift > -0.77
    }
}

study SiteStudy {
    title: "literal sites"
    design: parallel_rct
    participants {
        sample_size: 60
        power: 0.88
    }
    outcomes {
        primary: endpoint_a
    }
    analysis {
        hypothesis H1 {
            outcome: endpoint_a
            direction: greater
            effect_size: 0.99
        }
        alpha: 0.13
        correction: bonferroni
    }
}

deferral_policy SitePolicy for i64 route pharmacy_review {
    require max_tail_risk >= 0.17
}

audit SiteAudit for i64 {
    metrics {
        max_tail_risk: 0.19
    }
}

fn main() -> i64 with IO, Mut, Panic, Div {
    let y: f64 = keep(0.5) + unit(0.25)
    print_int(f64_to_bits(y) as i64)
    print("\n")
    0
}
EOF
ok_build sites.plain "${TMP}/sites.sio" "${TMP}/sites.plain.elf"
ok_build sites.rec "${TMP}/sites.sio" "${TMP}/sites.elf" --emit-loss-ledger "${TMP}/sites.ledger"
bound "${TMP}/sites.ledger" "${TMP}/sites.elf" sites
cmp -s "${TMP}/sites.elf" "${TMP}/sites.plain.elf" || gate_fail "sites: the ELF differs when --emit-loss-ledger is given"
want_sites=""
for lit in 0.11 0.22 0.33 0.44 0.55 0.66 0.77 0.88 0.99 0.13 0.17 0.19; do
  s_line="$(grep -n -m1 -F "${lit}" "${TMP}/sites.sio" | cut -d: -f1)"
  # Byte column: the glyph line has a two-byte character before its literal.
  s_col="$(LC_ALL=C awk -v n="${s_line}" -v t="${lit}" 'NR==n {print index($0, t)}' "${TMP}/sites.sio")"
  want_sites+="$(printf 'literal\tinexact\t%s\t%s\t%s' "${TMP}/sites.sio" "${s_line}" "${s_col}")"$'\n'
done
want_sites+=$'literals\texact=2\tinexact=12\tundetermined=0\tlisted=12'
[[ "$(literal_section "${TMP}/sites.ledger")" == "${want_sites}" ]] \
  || { diff <(printf '%s\n' "${want_sites}") <(literal_section "${TMP}/sites.ledger") >&2 || true
       gate_fail "sites: a float literal outside an expression is not counted (expected on the left, ledger on the right)"; }
accepted sites "${TMP}/sites.ledger" "${TMP}/sites.elf"

# The sources. Each number is the count of lines of code (not comments) that
# match, as of the commit that wrote this step. A different count means a
# float-literal site was added or removed: check that the new site converts
# through Parser::current() or calls parser_ll_note_float, add it to the
# program above if a program can reach it, and then update the number.
#   exprs.sio  FloatLit 3: parse_primary -> parse_float_literal, and two
#              lookaheads inside parse_c99_hex_float_literal
#   types.sio  FloatLit 5: two refinement bounds, the Knowledge constraint, two
#              epsilon bounds -- all read current().float_value
#   items.sio  FloatLit 5: audit value, `require` threshold, property bound
#              (current().float_value); study value (own reader, noted);
#              claim value (text, not converted)
#   parser.sio parser_parse_float_token( 3: its definition, Parser::current(),
#              and parser_ll_note_float
#   items.sio  study_parse_name_f64( 2: its definition and its one caller
site_census() {
  local file="self-hosted/parser/$1" pattern="$2" want="$3" got
  require_file "${file}"
  got="$(grep -v '^[[:space:]]*//' "${file}" | grep -c -F -- "${pattern}" || true)"
  [[ "${got}" == "${want}" ]] \
    || gate_fail "literal census: ${file} has ${got} line(s) with '${pattern}', this gate knows ${want}; a float-literal site was added or removed (see the comment above site_census in ${BASH_SOURCE[0]})"
}
site_census exprs.sio 'TokenKind::FloatLit' 3
site_census types.sio 'TokenKind::FloatLit' 5
site_census items.sio 'TokenKind::FloatLit' 5
for f in patterns.sio stmts.sio mod.sio projections.sio recovery.sio ast.sio f128_literal.sio; do
  site_census "${f}" 'TokenKind::FloatLit' 0
done
site_census parser.sio 'parser_parse_float_token(' 3
site_census items.sio 'study_parse_name_f64(' 2
grep -v '^[[:space:]]*//' self-hosted/parser/parser.sio | grep -A3 -F 'tok.float_value = parser_parse_float_token(' | grep -qF 'parser_ll_note_float(self.pos, true)' \
  || gate_fail "literal census: Parser::current() no longer notes the literal right after it converts the token"

# --- 12. Review findings: f32 without a cast, arguments after --, paths, launcher ---

# R3. The type f32 is carried as f64 wherever it is declared, not only where it
# is spelled `as f32`: a binding, a parameter, arithmetic, a struct field. This
# program has no `as f32`; each line prints the f64 bits of 0.1 (or of
# 0.1 + 0.1 + 0.1 in f64), which binary32 rounding would have changed.
cat > "${TMP}/f32decl.sio" <<'EOF'
fn show(tag: i64, x: f64) with IO, Mut, Panic, Div {
    print_int(tag)
    print(" ")
    print_int(f64_to_bits(x) as i64)
    print("\n")
}

fn narrow(x: f32) -> f32 { x }

struct P { a: f32 }

fn main() -> i64 with IO, Mut, Panic, Div {
    let x: f32 = 0.1
    show(1, x as f64)
    let y: f32 = narrow(0.1)
    show(2, y as f64)
    let s: f32 = x + x + x
    show(3, s as f64)
    let p = P { a: 0.1 }
    show(4, p.a as f64)
    0
}
EOF
lowering_event f32decl 111 f32_carried_as_f64 rounding-shift 53
chmod +x "${TMP}/f32decl.elf"
[[ "$("${TMP}/f32decl.elf" | head -n1)" == "1 4591870180066957722" ]] \
  || gate_fail "f32decl: the program no longer prints the f64 bits of 0.1 for an f32 binding; the event 111 may be stale"
# One declaration shape at a time.
f32_shape() {  # TAG BODY...
  local tag="$1"; shift
  printf '%s\n' "$@" > "${TMP}/${tag}.sio"
  ok_build "${tag}" "${TMP}/${tag}.sio" "${TMP}/${tag}.elf" --emit-loss-ledger "${TMP}/${tag}.ledger"
  [[ -n "$(events "${TMP}/${tag}.ledger" | awk -F'\t' '$2==111 && $3=="f32_carried_as_f64" && $7=="rounding-shift"')" ]] \
    || { cat "${TMP}/${tag}.ledger" >&2; gate_fail "${tag}: an f32 declaration produced no event 111"; }
}
f32_shape f32.let    'fn main() -> i64 {' '    let x: f32 = 0.1' '    if (x as f64) > 0.0 { return 0 }' '    1' '}'
f32_shape f32.param  'fn pos(x: f32) -> i64 { if (x as f64) > 0.0 { 0 } else { 1 } }' 'fn main() -> i64 {' '    pos(0.1)' '}'
f32_shape f32.field  'struct P { a: f32 }' 'fn main() -> i64 {' '    let p = P { a: 0.1 }' '    if (p.a as f64) > 0.0 { return 0 }' '    1' '}'
f32_shape f32.array  'fn main() -> i64 {' '    let a: [f32; 2] = [0.1, 0.2]' '    if (a[0] as f64) > 0.0 { return 0 }' '    1' '}'
f32_shape f32.alias  'type R = f32' 'fn main() -> i64 {' '    let x: R = 0.1' '    if (x as f64) > 0.0 { return 0 }' '    1' '}'
f32_shape f32.global 'var G: f32 = 0.1' 'fn main() -> i64 {' '    if (G as f64) > 0.0 { return 0 }' '    1' '}'
# A program with no f32 anywhere reports none.
[[ -z "$(events "${TMP}/c01.ledger" | awk -F'\t' '$2==111')" ]] || gate_fail "c01: an event 111 in a program without f32"

# R5. Arguments after `--` belong to the program that `run` starts.
cat > "${TMP}/args.sio" <<'EOF'
fn main() -> i64 with IO, Mut, Panic, Div, Alloc {
    print_int(arg_count())
    print("\n")
    var i: i64 = 0
    while i < arg_count() {
        print(get_arg(i))
        print("\n")
        i = i + 1
    }
    0
}
EOF
raw r5.run run "${TMP}/args.sio" -o "${TMP}/args.elf" -- --max-loss=3 hello
[[ "${RC}" -eq 0 ]] || { tail -6 "${TMP}/r5.run.log" >&2; gate_fail "r5: 'run SRC -- --max-loss=3 hello' was refused (exit ${RC}); arguments after -- are the program's"; }
[[ "$(tail -n3 "${TMP}/r5.run.log")" == $'2\n--max-loss=3\nhello' ]] \
  || { tail -6 "${TMP}/r5.run.log" >&2; gate_fail "r5: the program did not receive its two arguments"; }
# Before `--` it is still a ledger option, and `run` has none.
usage_error r5.before "" "build" run "${TMP}/args.sio" -o "${TMP}/args2.elf" --max-loss=loss-free -- hello

# R6a. The ledger path is not the source file, by name or by another name.
cp "${C01}" "${TMP}/src6.sio"
ln "${TMP}/src6.sio" "${TMP}/src6.hardlink"
usage_error r6a.name "${TMP}/r6.elf" "source file" build "${TMP}/src6.sio" --target native -o "${TMP}/r6.elf" --emit-loss-ledger "${TMP}/src6.sio"
usage_error r6a.link "${TMP}/r6.elf" "source file" build "${TMP}/src6.sio" --target native -o "${TMP}/r6.elf" --emit-loss-ledger "${TMP}/src6.hardlink"
# Nor is the output: while recording, what is at the output path is removed
# before compiling.
usage_error r6a.out "" "source file" build "${TMP}/src6.sio" --target native -o "${TMP}/src6.sio" --max-loss=loss-free
usage_error r6a.outlink "" "source file" build "${TMP}/src6.sio" --target native -o "${TMP}/src6.hardlink" --emit-loss-ledger "${TMP}/r6.ledger"
cmp -s "${TMP}/src6.sio" "${C01}" || gate_fail "r6a: the source file was changed by a refused command line"

# R6b. While recording, files are written by rename: an existing output or
# ledger path must be a regular file.
printf 'target\n' > "${TMP}/real6.out"
ln -s real6.out "${TMP}/link6.out"
ln -s nowhere6 "${TMP}/dangling6"
usage_error r6b.outlink "" "symbolic link" build "${C01}" --target native -o "${TMP}/link6.out" --max-loss=loss-free
usage_error r6b.ledlink "${TMP}/r6.elf" "symbolic link" build "${C01}" --target native -o "${TMP}/r6.elf" --emit-loss-ledger "${TMP}/link6.out"
usage_error r6b.dangling "" "symbolic link" build "${C01}" --target native -o "${TMP}/dangling6" --max-loss=loss-free
usage_error r6b.devnull "" "not a regular file" build "${C01}" --target native -o /dev/null --max-loss=loss-free
usage_error r6b.devnull.l "${TMP}/r6.elf" "not a regular file" build "${C01}" --target native -o "${TMP}/r6.elf" --emit-loss-ledger /dev/null
usage_error r6b.dir "" "not a regular file" build "${C01}" --target native -o "${TMP}/adir" --max-loss=loss-free
[[ -L "${TMP}/link6.out" && "$(cat "${TMP}/real6.out")" == "target" && -L "${TMP}/dangling6" && ! -e "${TMP}/nowhere6" ]] \
  || gate_fail "r6b: a refused command line changed a symbolic link or its target"
# Without a ledger option the rule does not apply: nothing about an ordinary
# build changes.
raw r6b.plain build "${C01}" --target native -o /dev/null
[[ "${RC}" -eq 0 ]] || gate_fail "r6b: an ordinary build to /dev/null fails (exit ${RC}); the path rule must apply to recording builds only"

# R6c. The recorded ELF gets mode 755 under the process umask, as an ordinary
# streamed ELF does; the small (buffered) one too, which unrecorded is 644.
(
  umask 027
  timeout 300 "${MADAROS}" build "${C01}" --target native -o "${TMP}/um.plain.elf" > "${TMP}/um.plain.log" 2>&1
  timeout 300 "${MADAROS}" build "${C01}" --target native -o "${TMP}/um.rec.elf" --emit-loss-ledger "${TMP}/um.rec.ledger" > "${TMP}/um.rec.log" 2>&1
  timeout 300 "${MADAROS}" build "${TMP}/tiny.sio" --target native -o "${TMP}/um.tiny.elf" --max-loss=loss-free > "${TMP}/um.tiny.log" 2>&1
) || gate_fail "r6c: a build under umask 027 failed"
[[ "$(stat -c %a "${TMP}/um.plain.elf")" == "750" ]] || gate_fail "r6c: the premise changed: an ordinary streamed ELF under umask 027 has mode $(stat -c %a "${TMP}/um.plain.elf"), expected 750"
[[ "$(stat -c %a "${TMP}/um.rec.elf")" == "750" ]] || gate_fail "r6c: a recorded ELF under umask 027 has mode $(stat -c %a "${TMP}/um.rec.elf"), expected 750"
[[ "$(stat -c %a "${TMP}/um.tiny.elf")" == "750" ]] || gate_fail "r6c: a small recorded ELF under umask 027 has mode $(stat -c %a "${TMP}/um.tiny.elf"), expected 750"
[[ "$(stat -c %a "${TMP}/um.rec.ledger")" == "640" ]] || gate_fail "r6c: the ledger under umask 027 has mode $(stat -c %a "${TMP}/um.rec.ledger"), expected 640"

# R6d. Stale temporaries are removed, not reused: the ledger does not inherit
# the mode of an old <ledger>.pharos-tmp.
printf 'stale\n' > "${TMP}/st.elf.pharos-tmp"; chmod 600 "${TMP}/st.elf.pharos-tmp"
printf 'stale\n' > "${TMP}/st.ledger.pharos-tmp"; chmod 600 "${TMP}/st.ledger.pharos-tmp"
( umask 022; timeout 300 "${MADAROS}" build "${C01}" --target native -o "${TMP}/st.elf" --emit-loss-ledger "${TMP}/st.ledger" > "${TMP}/st.log" 2>&1 ) \
  || gate_fail "r6d: the build failed over stale temporaries"
bound "${TMP}/st.ledger" "${TMP}/st.elf" r6d
[[ "$(stat -c %a "${TMP}/st.ledger")" == "644" ]] || gate_fail "r6d: the ledger has mode $(stat -c %a "${TMP}/st.ledger"); it inherited a stale temporary's mode"
[[ ! -e "${TMP}/st.elf.pharos-tmp" && ! -e "${TMP}/st.ledger.pharos-tmp" ]] || gate_fail "r6d: a temporary file was left behind"

# R2. The launcher forwards a ledger option only to a compiler that implements
# it. A binary that predates the ledger ignores unknown options: it would
# compile, exit 0, write no ledger and refuse nothing. OLD is the compiler
# under test with the two messages the launcher probes for made unfindable; it
# stands for any binary without them.
OLD="${TMP}/old_raw"
perl -0pe 's/--emit-loss-ledger requires a path/--emit-loss-ledger requires_a_path/g; s/is not a loss grade; the grades are loss-free/is_not a loss grade; the grades are loss-free/g' "${MADAROS}" > "${OLD}"
chmod +x "${OLD}"
[[ "$(stat -c %s "${OLD}")" == "$(stat -c %s "${MADAROS}")" ]] || gate_fail "r2: could not prepare the stand-in for an old compiler"
if grep -aqF -- '--emit-loss-ledger requires a path' "${OLD}"; then gate_fail "r2: the stand-in still carries the probed message"; fi
# launcher TAG WANT_RC RAW ARGS...  (bin/souc)
launcher() {
  local tag="$1" want="$2" rawbin="$3"; shift 3
  local rc=0
  MADAROS_RAW_BIN="${rawbin}" ./bin/souc "$@" > "${TMP}/${tag}.log" 2>&1 || rc=$?
  [[ "${rc}" -eq "${want}" ]] || { tail -8 "${TMP}/${tag}.log" >&2; gate_fail "${tag}: bin/souc $* exited ${rc}, expected ${want}"; }
}
launcher r2.emit 2 "${OLD}" compile "${C01}" -o "${TMP}/r2.elf" --emit-loss-ledger "${TMP}/r2.ledger"
grep -qF "predates the loss ledger" "${TMP}/r2.emit.log" && grep -qF "${OLD}" "${TMP}/r2.emit.log" \
  || { tail -4 "${TMP}/r2.emit.log" >&2; gate_fail "r2.emit: the refusal must name the binary and say it predates the loss ledger"; }
launcher r2.budget 2 "${OLD}" compile "${C01}" -o "${TMP}/r2.elf" --max-loss=loss-free
launcher r2.both 2 "${OLD}" build "${C01}" -o "${TMP}/r2.elf" --emit-loss-ledger "${TMP}/r2.ledger" --max-loss loss-free
[[ ! -e "${TMP}/r2.elf" && ! -e "${TMP}/r2.ledger" ]] || gate_fail "r2: a refused launcher call wrote a file"
# The raw pass-through of bin/madaros is guarded the same way.
prc=0
MADAROS_RAW_BIN="${OLD}" ./bin/madaros --native-v2-compile "${C01}" -o "${TMP}/r2.pt.elf" --max-loss=loss-free > "${TMP}/r2.pt.log" 2>&1 || prc=$?
[[ "${prc}" -eq 2 && ! -e "${TMP}/r2.pt.elf" ]] || { tail -4 "${TMP}/r2.pt.log" >&2; gate_fail "r2.pt: the pass-through handed a ledger option to a binary without the ledger (exit ${prc})"; }
# Without a ledger option the same binary is used as before.
launcher r2.plain 0 "${OLD}" compile "${C01}" -o "${TMP}/r2.plain.elf"
cmp -s "${TMP}/r2.plain.elf" "${TMP}/c01.plain.elf" || gate_fail "r2.plain: the stand-in compiler does not build the same ELF"
# The committed prebuilt, when it is one that predates the ledger.
PREBUILT="${REPO_ROOT}/bin/madaros-linux-x86_64"
prebuilt_checked=0
if [[ -x "${PREBUILT}" ]] && ! grep -aqF -- '--emit-loss-ledger requires a path' "${PREBUILT}"; then
  launcher r2.prebuilt 2 "${PREBUILT}" compile "${C01}" -o "${TMP}/r2.pre.elf" --emit-loss-ledger "${TMP}/r2.pre.ledger" --max-loss=loss-free
  [[ ! -e "${TMP}/r2.pre.elf" && ! -e "${TMP}/r2.pre.ledger" ]] || gate_fail "r2.prebuilt: a refused launcher call wrote a file"
  prebuilt_checked=1
fi
# The legacy engine has no ledger; its option loop used to drop the options.
LEAN="${REPO_ROOT}/bin/souc-lean-single-x86_64"
lean_checked=0
if [[ -x "${LEAN}" ]]; then
  for opt in "--max-loss=loss-free" "--emit-loss-ledger ${TMP}/r2.lean.ledger"; do
    lrc=0
    # shellcheck disable=SC2086
    SOUNIO_SOUC_ENGINE=lean_single ./bin/souc compile "${C01}" -o "${TMP}/r2.lean.elf" ${opt} > "${TMP}/r2.lean.log" 2>&1 || lrc=$?
    [[ "${lrc}" -ne 0 && ! -e "${TMP}/r2.lean.elf" && ! -e "${TMP}/r2.lean.ledger" ]] \
      || { tail -4 "${TMP}/r2.lean.log" >&2; gate_fail "r2.lean: the legacy engine accepted '${opt}' (exit ${lrc}) and ignored it"; }
    grep -qF "loss-ledger option" "${TMP}/r2.lean.log" || gate_fail "r2.lean: the refusal of '${opt}' does not say why"
  done
  lean_checked=1
fi
# `run` through the launcher: a ledger option before -- is refused, naming
# build; after -- it is the program's argument.
launcher r2.run 2 "${MADAROS}" run "${TMP}/args.sio" --max-loss=3
grep -qF "build" "${TMP}/r2.run.log" || gate_fail "r2.run: the refusal does not name the build verb"
launcher r2.run.ok 0 "${MADAROS}" run "${TMP}/args.sio" -- --max-loss=3 hello
[[ "$(tail -n3 "${TMP}/r2.run.ok.log")" == $'2\n--max-loss=3\nhello' ]] \
  || { tail -6 "${TMP}/r2.run.ok.log" >&2; gate_fail "r2.run.ok: the program did not receive its arguments through the launcher"; }
# The launcher removes the output before every build, so it applies the path
# rules itself, before it removes anything.
launcher r6.l.link 2 "${MADAROS}" compile "${C01}" -o "${TMP}/link6.out" --max-loss=loss-free
[[ -L "${TMP}/link6.out" && "$(cat "${TMP}/real6.out")" == "target" ]] || gate_fail "r6.l.link: the launcher removed or replaced a symbolic link given as output"
launcher r6.l.src 2 "${MADAROS}" compile "${TMP}/src6.sio" -o "${TMP}/r6.l.elf" --emit-loss-ledger "${TMP}/src6.hardlink"
cmp -s "${TMP}/src6.sio" "${C01}" && [[ -e "${TMP}/src6.hardlink" ]] || gate_fail "r6.l.src: the launcher removed or changed the source file given as ledger path"
# And it cannot leave an old ledger beside a missing ELF.
printf 'old\n' > "${TMP}/r4.l.elf"; printf 'old\n' > "${TMP}/r4.l.ledger"
lrc=0
MADAROS_RAW_BIN="${MADAROS}" ./bin/souc compile "${C01}" -o "${TMP}/r4.l.elf" --emit-loss-ledger "${TMP}/r4.l.ledger" --max-loss=bogus \
  > "${TMP}/r4.l.log" 2>&1 || lrc=$?
[[ "${lrc}" -ne 0 ]] || gate_fail "r4.l: the launcher accepted --max-loss=bogus"
[[ ! -e "${TMP}/r4.l.elf" && ! -e "${TMP}/r4.l.ledger" ]] || gate_fail "r4.l: after a failed launcher build an old ELF or an old ledger is still there"

echo "PHAROS_LIVE_EMISSION_GATE_OK ledgers=10 usage_errors=10 lowering_events=3 cache_bypass=1 literal_sections=4 literal_sites=12 small_elf_mode_without_flag=${TINY_PLAIN_MODE} f32_shapes=7 path_rules=11 launcher_checks=11 prebuilt_checked=${prebuilt_checked} lean_single_checked=${lean_checked} madaros=${MADAROS}"
gate_pass "pharos_live_emission_gate"
