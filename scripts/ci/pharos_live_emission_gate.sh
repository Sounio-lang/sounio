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
#   7. the three lowering events: an `as f32` cast (111, rounding-shift), a
#      Knowledge binary operation (112) and a Knowledge constructor with a
#      provenance argument (113), both provenance-collapse; the grade of stage
#      110 is the composition of its events;
#   8. the flag is forwarded by bin/souc compile, and refused outside the
#      `build` verb with a message that names `build`;
#   9. the temporary variable SOUNIO_LOSS_LEDGER_DEBUG is gone.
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

lowering_event f32 111 f32_cast_elided rounding-shift 53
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

pub fn scale(x: f64) -> f64 { x * 2.0 + 0.0 }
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
ok_build two.rec "${TWO}" "${TMP}/two.rec.elf" -O --emit-loss-ledger "${TMP}/two.rec.ledger"
cache_after="$(cd "${TMP}/cache" && find . -type f -exec sha256sum {} + | LC_ALL=C sort)"
unset SOUNIO_MODULE_IR_CACHE_DIR SOUNIO_NATIVE_CODE_CACHE_DIR
bound "${TMP}/two.rec.ledger" "${TMP}/two.rec.elf" two.rec
[[ -n "$(events "${TMP}/two.rec.ledger")" ]] || gate_fail "two.rec: a warm cache emptied the ledger"
cmp -s "${TMP}/two.rec.ledger" "${TMP}/two.ref.ledger" \
  || { diff "${TMP}/two.ref.ledger" "${TMP}/two.rec.ledger" >&2 || true; gate_fail "two.rec: with warm caches the ledger differs from the ledger of an uncached build"; }
cmp -s "${TMP}/two.rec.elf" "${TMP}/two.ref.elf" || gate_fail "two.rec: with warm caches the recorded ELF differs from the uncached one"
[[ "${cache_before}" == "${cache_after}" ]] || gate_fail "two.rec: a recording build changed the cache directory"
if grep -qE 'module_ir_cache: hit|hit mode=' "${TMP}/two.rec.log"; then
  gate_fail "two.rec: a recording build reports a cache hit"
fi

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

echo "PHAROS_LIVE_EMISSION_GATE_OK ledgers=10 usage_errors=10 lowering_events=3 cache_bypass=1 small_elf_mode_without_flag=${TINY_PLAIN_MODE} madaros=${MADAROS}"
gate_pass "pharos_live_emission_gate"
