#!/usr/bin/env bash
# Pharos Live events gate (Task 4).
#
# Builds each corpus program with -O and --emit-loss-ledger <file> and checks
# what the optimiser's brackets and notes recorded:
#   - schema line, no unaccounted-silence, pass ids and names from the table;
#   - every corpus event is graded loss-free, with one exception that is
#     required exactly where it occurs: the common-subexpression pass (id 10)
#     replacing a floating-point `b + a` or `b * a` by a copy of an earlier
#     `a + b` or `a * b`. That merge can change the payload of a NaN result, so
#     it is an itemised event (site = instruction index, count 1) graded
#     rounding-shift: two in c13_nan_payload_commute, one in
#     c07_common_subexpr, none anywhere else. An integer merge with swapped
#     operands and a float merge in the same operand order stay loss-free
#     (control program);
#   - events from at least three distinct passes across the corpus;
#   - the research pass (id 1) is silent by default and, with
#     SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1, reports exactly one
#     `reassociation` event, and the program's output changes accordingly;
#   - a silenced reporter shows up as unaccounted-silence and the ELF does not
#     change (silencing affects the REPORT only);
#   - recording does not change the ELF; no -O means no event lines; two builds
#     give identical ledgers.
#
# Usage: bash scripts/ci/pharos_live_events_gate.sh [--madaros PATH]
# The raw binary is used because bin/madaros refuses -O (bin/madaros:682).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "pharos_live_events_gate"

MADAROS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --madaros) MADAROS="$2"; shift 2 ;;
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

# Pass table: id -> name (identifiers fixed by the plan).
declare -A PASS_NAME=(
  [1]=integral_center [2]=dedup_imm [3]=const_fold [4]=copy_prop [5]=dse
  [6]=redundant_jump [7]=jump_to_return [8]=dead_after_jump [9]=dead_label
  [10]=cse [11]=dce [12]=sccp [13]=compact_nops
)

# build SRC OUT_ELF LEDGER_OR_EMPTY [ENV=VAL ...] -- [FLAGS...]
build() {
  local src="$1" elf="$2" ledger="$3"; shift 3
  local envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
  [[ "${1:-}" == "--" ]] && shift
  local log="${elf}.log"
  local flags=("$@")
  if [[ -n "${ledger}" ]]; then flags+=(--emit-loss-ledger "${ledger}"); fi
  rm -f "${elf}" ${ledger:+"${ledger}"}
  env "${envs[@]}" timeout 300 "${MADAROS}" build "${src}" --target native -o "${elf}" "${flags[@]}" >"${log}" 2>&1 \
    || { tail -20 "${log}" >&2; gate_fail "build failed: ${src} $*"; }
  [[ -s "${elf}" ]] || gate_fail "no ELF produced: ${src} $*"
  # The raw binary leaves small outputs at mode 644; bin/madaros sets the bit.
  chmod +x "${elf}"
  [[ "$(head -c4 "${elf}" | od -An -tx1 | tr -d ' \n')" == "7f454c46" ]] || gate_fail "not an ELF: ${elf}"
}

# events LEDGER -> the event lines
events() { awk -F'\t' '$1=="event"' "$1"; }

mapfile -t CORPUS < <(git -c core.preloadIndex=false ls-files --cached --others --exclude-standard 'tests/pharos_live/corpus/*.sio' | sort)
[[ "${#CORPUS[@]}" -ge 13 ]] || gate_fail "corpus has ${#CORPUS[@]} programs, expected at least 13"

declare -A SEEN=()
declare -A SWAPPED=()
for src in "${CORPUS[@]}"; do
  name="$(basename "${src}" .sio)"
  L="${TMP}/${name}.ledger"
  build "${src}" "${TMP}/${name}.rec.elf" "${L}" -- -O
  [[ -s "${L}" ]] || gate_fail "${name}: no ledger written at ${L}"
  [[ "$(head -n1 "${L}")" == $'pharos-ledger\t2' ]] || gate_fail "${name}: first line is not 'pharos-ledger<TAB>2'"
  while IFS=$'\t' read -r tag pid pname fn site count grade bits; do
    [[ "${tag}" == "event" ]] || continue
    [[ "${grade}" != "unaccounted-silence" ]] || gate_fail "${name}: unaccounted-silence event for pass ${pid} (${pname}) in fn ${fn}"
    [[ "${pid}" =~ ^[0-9]+$ ]] && (( pid >= 1 && pid <= 13 )) || gate_fail "${name}: pass id out of range: ${pid}"
    [[ "${PASS_NAME[${pid}]}" == "${pname}" ]] || gate_fail "${name}: pass ${pid} is named '${pname}', table says '${PASS_NAME[${pid}]}'"
    if [[ "${grade}" == "rounding-shift" ]]; then
      [[ "${pid}" == "10" && "${site}" =~ ^[0-9]+$ && "${count}" == "1" && "${bits}" == "53" ]] \
        || gate_fail "${name}: a rounding-shift event must be an itemised cse merge (pass 10, site >= 0, count 1, bits 53); got pass ${pid} site ${site} count ${count} bits ${bits}"
      SWAPPED[${name}]=$(( ${SWAPPED[${name}]:-0} + 1 ))
    else
      [[ "${grade}" == "loss-free" ]] || gate_fail "${name}: event of pass ${pid} graded '${grade}', expected loss-free"
    fi
    SEEN[${pid}]=$(( ${SEEN[${pid}]:-0} + 1 ))
  done < "${L}"
  want120="loss-free"
  [[ -z "${SWAPPED[${name}]:-}" ]] || want120="rounding-shift"
  got120="$(awk -F'\t' '$1=="stage" && $2=="120" {print $5}' "${L}")"
  [[ "${got120}" == "${want120}" ]] || gate_fail "${name}: optimiser stage graded '${got120}', its events compose to ${want120}"

  # Recording must not change the ELF.
  build "${src}" "${TMP}/${name}.plain.elf" "" -- -O
  cmp -s "${TMP}/${name}.rec.elf" "${TMP}/${name}.plain.elf" \
    || gate_fail "${name}: the -O ELF differs when --emit-loss-ledger is given"

  # Without -O: a ledger, and no event lines.
  build "${src}" "${TMP}/${name}.noopt.elf" "${TMP}/${name}.noopt.ledger" --
  [[ -s "${TMP}/${name}.noopt.ledger" ]] || gate_fail "${name}: no ledger without -O"
  [[ -z "$(events "${TMP}/${name}.noopt.ledger")" ]] || gate_fail "${name}: event lines in a build without -O"
done

# The swapped float merges are exactly these.
swapped_list="$(for k in "${!SWAPPED[@]}"; do echo "${k}=${SWAPPED[${k}]}"; done | LC_ALL=C sort | tr '\n' ' ')"
[[ "${swapped_list}" == "c07_common_subexpr=1 c13_nan_payload_commute=2 " ]] \
  || gate_fail "swapped float cse merges are '${swapped_list}', expected 'c07_common_subexpr=1 c13_nan_payload_commute=2 '"

# Control: integer merges with swapped operands, and a float merge in the same
# operand order, are exact and stay loss-free.
cat > "${TMP}/cse_control.sio" <<'EOF'
fn show(tag: i64, x: f64) with IO, Mut, Panic, Div {
    print_int(tag)
    print(" ")
    print_int(f64_to_bits(x) as i64)
    print("\n")
}

fn int_swapped(a: i64, b: i64) -> i64 {
    let x = a + b
    let y = b + a
    let p = a * b
    let q = b * a
    if x == 0 { return p }
    y + q
}

fn float_same_order(a: f64, b: f64) -> f64 {
    let x = a + b
    let y = a + b
    if f64_to_bits(x) == 0 { return x }
    y
}

fn main() -> i64 with IO, Mut, Panic, Div {
    print_int(int_swapped(3, 4))
    print("\n")
    show(1, float_same_order(1.5, 2.25))
    0
}
EOF
build "${TMP}/cse_control.sio" "${TMP}/cse_control.elf" "${TMP}/cse_control.ledger" -- -O
n_cse="$(events "${TMP}/cse_control.ledger" | awk -F'\t' '$2==10 {s+=$6} END{print s+0}')"
[[ "${n_cse}" -ge 3 ]] || gate_fail "cse control: expected at least 3 merges (two integer, one float), counted ${n_cse}"
n_bad="$(events "${TMP}/cse_control.ledger" | awk -F'\t' '$7!="loss-free"' | wc -l)"
[[ "${n_bad}" -eq 0 ]] || { events "${TMP}/cse_control.ledger" >&2; gate_fail "cse control: an integer merge or a same-order float merge was graded above loss-free"; }

passes_seen="${#SEEN[@]}"
(( passes_seen >= 3 )) || gate_fail "events from only ${passes_seen} distinct pass id(s) across the corpus (need >= 3): ${!SEEN[*]}"

# Research positive control.
FIX=scripts/ci/fixtures/sco_exact_integral_center/enforce.sio
[[ -f "${FIX}" ]] || gate_fail "missing fixture ${FIX}"
build "${FIX}" "${TMP}/fix.plain.elf" "${TMP}/fix.plain.ledger" -- -O
n1="$(events "${TMP}/fix.plain.ledger" | awk -F'\t' '$2==1' | wc -l)"
[[ "${n1}" -eq 0 ]] || gate_fail "fixture without the research variable has ${n1} pass-1 event(s)"
build "${FIX}" "${TMP}/fix.res.elf" "${TMP}/fix.res.ledger" SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1 -- -O
mapfile -t R1 < <(events "${TMP}/fix.res.ledger" | awk -F'\t' '$2==1')
[[ "${#R1[@]}" -eq 1 ]] || gate_fail "fixture with the research variable has ${#R1[@]} pass-1 events, expected exactly 1"
IFS=$'\t' read -r _t _pid _pn _fn r_site r_count r_grade _bits <<<"${R1[0]}"
[[ "${r_count}" == "1" ]] || gate_fail "research event count is ${r_count}, expected 1"
[[ "${r_grade}" == "reassociation" ]] || gate_fail "research event grade is '${r_grade}', expected reassociation"
[[ "${r_site}" =~ ^[0-9]+$ ]] || gate_fail "research event site is '${r_site}', expected >= 0"
out_plain="$("${TMP}/fix.plain.elf" 2>&1 || true)"
out_res="$("${TMP}/fix.res.elf" 2>&1 || true)"
[[ "${out_plain}" == "0.000000" ]] || gate_fail "plain -O fixture printed '${out_plain}', expected 0.000000"
[[ "${out_res}" == "1.000000" ]] || gate_fail "research fixture printed '${out_res}', expected 1.000000"

# Silenced reporter on c04_div_const.
C04=tests/pharos_live/corpus/c04_div_const.sio
first_pass="$(events "${TMP}/c04_div_const.ledger" | head -n1 | cut -f2)"
first_fn="$(events "${TMP}/c04_div_const.ledger" | head -n1 | cut -f4)"
[[ -n "${first_pass}" ]] || gate_fail "c04_div_const produced no event to silence"
build "${C04}" "${TMP}/c04.silent.elf" "${TMP}/c04.silent.ledger" "SOUNIO_LOSS_LEDGER_SILENCE_PASS=${first_pass}" -- -O
n_sil="$(events "${TMP}/c04.silent.ledger" | awk -F'\t' -v p="${first_pass}" -v f="${first_fn}" '$2==p && $4==f && $7=="unaccounted-silence"' | wc -l)"
[[ "${n_sil}" -ge 1 ]] || gate_fail "silencing pass ${first_pass} produced no unaccounted-silence event for it in fn ${first_fn}"
n_left="$(events "${TMP}/c04.silent.ledger" | awk -F'\t' -v p="${first_pass}" '$2==p && $7!="unaccounted-silence"' | wc -l)"
[[ "${n_left}" -eq 0 ]] || gate_fail "pass ${first_pass} still reports ${n_left} event(s) while silenced"
cmp -s "${TMP}/c04.silent.elf" "${TMP}/c04_div_const.plain.elf" \
  || gate_fail "silencing pass ${first_pass} changed the ELF (it must change the report only)"

# Determinism.
build "${C04}" "${TMP}/c04.again.elf" "${TMP}/c04.again.ledger" -- -O
cmp -s "${TMP}/c04_div_const.ledger" "${TMP}/c04.again.ledger" || gate_fail "two builds of c04_div_const gave different ledgers"

echo "PHAROS_LIVE_EVENTS_GATE_OK programs=${#CORPUS[@]} passes_seen=${passes_seen}"
gate_pass "pharos_live_events_gate"
