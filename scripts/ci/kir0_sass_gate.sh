#!/usr/bin/env bash
# scripts/ci/kir0_sass_gate.sh
#
# kir 0-draft -> NVIDIA SASS lowering gate (third kir0 backend, rmsnorm slice, sm_75 + sm_89).
#
# Chain under test, Sounio compiled by Madaros:
#   self-hosted/gpu/kir/rmsnorm.kir --kir0_sass.sio--> program (encoder input)
#                                   --sass_encode.sio--> instruction words
# Diversity rule: an independent C++23 twin (tests/oracles/sass/rmsnorm_sass_twin.cpp, a
# hand-written program, not a kir reader) must print the same program, and the C++23 encoder
# twin the same words. Both programs and both word files must equal the committed goldens
# tests/oracles/sass/rmsnorm_sm{75,89}.{tsv,words}; the words were checked once by round trip
# through NVIDIA nvdisasm 13.2 (rmsnorm_nvdisasm_sm{75,89}.txt; measurement only, not in CI).
#
# Also required:
#   * every control word in the program is in tests/oracles/sass/ctrl_allowlist.txt (values
#     observed in ptxas output): no other scheduling value can reach the silicon;
#   * no MUFU, FCHK, CALL or vendor subroutine: det.div / det.sqrt are integer digit
#     recurrence (the program uses only the forms the encoder knows, and none of those);
#   * the interpreter check of the twin: the emitted div/sqrt routines, executed by the
#     twin's interpreter, equal a transliteration of Det/Binary32DivSqrt.lean and x86
#     divss/sqrtss (FTZ|DAZ) on edge cases plus 200000 pseudo-random inputs;
#   * the reader/checker copy (state marker to emission marker) equals kir0_gfx1201.sio, and
#     every refusal mutant of kir0_gfx1201_gate.sh is refused (exit 1) by kir0_sass too.
#
#   --selftest   mutate the lowering (an rne threshold; a control word; the NaN constant) and
#                require the gate to catch each mutant.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/sass"
K="$ROOT/self-hosted/gpu/kir"
SOUC="${SOUC:-$ROOT/bin/souc}"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

compile() {
  if ! SOUNIO_SOUC_ENGINE=madaros "$SOUC" compile "$1" -o "$2" >"$W/souc.log" 2>&1; then
    tail -20 "$W/souc.log" >&2
    echo "FAIL: Madaros could not compile $1" >&2
    return 1
  fi
  if ! grep -q '^Madaros v' "$W/souc.log"; then
    echo "FAIL: $1 was not compiled by Madaros" >&2
    return 1
  fi
  chmod +x "$2"
}

region() { awk '/^\/\/ -+ state \(numbers only\)$/ { f = 1 } /^\/\/ -+ emission$/ { f = 0 } f' "$1"; }

# allowlisted control words, as decimal
tonum() { local v; while read -r v; do printf '%d\n' "$v"; done; }
allowed() { awk '!/^#/ && NF { print $1 }' "$D/ctrl_allowlist.txt" | tonum | sort -u; }

ctrl_check() {  # program file; nonzero if a control word is outside the allowlist
  local p="$1"
  allowed >"$W/allow.txt"
  awk -F'\t' '{ n = split($3, f, " "); print f[n] }' "$p" | tonum | sort -u >"$W/used.txt"
  [[ -s "$W/allow.txt" && -s "$W/used.txt" ]] || { echo "FAIL: empty control-word list (allowlist or program)" >&2; return 1; }
  if comm -23 "$W/used.txt" "$W/allow.txt" | grep -q .; then
    echo "FAIL: control words outside ctrl_allowlist.txt in $(basename "$p"): $(comm -23 "$W/used.txt" "$W/allow.txt" | tr '\n' ' ')" >&2
    return 1
  fi
}

check_lowering() {  # lowering source; 0 = all checks pass
  local src="$1" fail=0 a
  compile "$src" "$W/kir0sass.elf" || return 1
  for a in 75 89; do
    local r=0
    "$W/kir0sass.elf" "$K/rmsnorm.kir" "$a" >"$W/sio$a.tsv" || r=$?
    if [[ $r -ne 0 ]]; then echo "FAIL: lowering exited $r (sm_$a)" >&2; return 1; fi
    if ! cmp -s "$W/sio$a.tsv" "$D/rmsnorm_sm$a.tsv"; then
      echo "FAIL: sm_$a program differs from tests/oracles/sass/rmsnorm_sm$a.tsv:" >&2
      diff "$D/rmsnorm_sm$a.tsv" "$W/sio$a.tsv" | head -6 >&2 || true
      fail=1
    fi
    ctrl_check "$W/sio$a.tsv" || fail=1
    # the div/sqrt sweep kernel: the same emit_div / emit_sqrt, one element per thread
    r=0
    "$W/kir0sass.elf" --divsqrt "$a" >"$W/ds$a.tsv" || r=$?
    if [[ $r -ne 0 ]]; then echo "FAIL: --divsqrt exited $r (sm_$a)" >&2; return 1; fi
    if ! cmp -s "$W/ds$a.tsv" "$D/divsqrt_sm$a.tsv"; then
      echo "FAIL: sm_$a divsqrt program differs from tests/oracles/sass/divsqrt_sm$a.tsv:" >&2
      diff "$D/divsqrt_sm$a.tsv" "$W/ds$a.tsv" | head -6 >&2 || true
      fail=1
    fi
    ctrl_check "$W/ds$a.tsv" || fail=1
  done
  return $fail
}

if [[ "${1:-}" == "--selftest" ]]; then
  for mut in 's/geu_i\(pt\(\), 0, pp, low, pow2\(k - 1\) \+ 1\)/geu_i(pt(), 0, pp, low, pow2(k - 1))/' \
             's/fn c_stg\(\) -> i64 \{ 242 \}/fn c_stg() -> i64 { 241 }/' \
             's/fn nan_bits\(\) -> i64 \{ 2143289344 \}/fn nan_bits() -> i64 { 2143289345 }/'; do
    perl -pe "$mut" "$K/kir0_sass.sio" >"$W/mutant.sio"
    if cmp -s "$W/mutant.sio" "$K/kir0_sass.sio"; then echo "FAIL (selftest): mutation '$mut' not applied" >&2; exit 1; fi
    if check_lowering "$W/mutant.sio" 2>/dev/null; then echo "FAIL (selftest): mutant '$mut' survived the gate" >&2; exit 1; fi
  done
  echo "PASS (selftest): rne-threshold, control-word and NaN-constant mutants of the lowering are caught"
  exit 0
fi

fail=0
if ! cmp -s <(region "$K/kir0_gfx1201.sio") <(region "$K/kir0_sass.sio"); then
  echo "FAIL: the reader/checker copies in kir0_gfx1201.sio and kir0_sass.sio differ:" >&2
  diff <(region "$K/kir0_gfx1201.sio") <(region "$K/kir0_sass.sio") | head -10 >&2 || true
  fail=1
fi
[[ "$(region "$K/kir0_sass.sio" | wc -l)" -gt 500 ]] || { echo "FAIL: shared region markers not found" >&2; fail=1; }
check_lowering "$K/kir0_sass.sio" || fail=1

# twin program, both encoders, goldens
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/twin" "$D/rmsnorm_sass_twin.cpp"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/enctwin" "$D/encode_twin.cpp"
compile "$ROOT/self-hosted/gpu/sass_encode.sio" "$W/enc.elf" || fail=1
for a in 75 89; do
  "$W/twin" emit "$a" >"$W/twin$a.tsv"
  if ! cmp -s "$W/twin$a.tsv" "$D/rmsnorm_sm$a.tsv"; then
    echo "FAIL: C++ twin sm_$a program differs from the golden:" >&2
    diff "$D/rmsnorm_sm$a.tsv" "$W/twin$a.tsv" | head -6 >&2 || true
    fail=1
  fi
  ctrl_check "$D/rmsnorm_sm$a.tsv" || fail=1
  "$W/enctwin" "$D/rmsnorm_sm$a.tsv" >"$W/tw$a.words" || { echo "FAIL: C++ encoder refused the sm_$a program" >&2; fail=1; }
  "$W/enc.elf" "$D/rmsnorm_sm$a.tsv" >"$W/sw$a.words" || { echo "FAIL: Sounio encoder refused the sm_$a program" >&2; fail=1; }
  for who in tw sw; do
    if ! cmp -s "$W/$who$a.words" "$D/rmsnorm_sm$a.words"; then
      echo "FAIL: $who sm_$a words differ from tests/oracles/sass/rmsnorm_sm$a.words" >&2
      fail=1
    fi
  done
  "$W/enctwin" "$D/divsqrt_sm$a.tsv" >"$W/dtw$a.words" || { echo "FAIL: C++ encoder refused the sm_$a divsqrt program" >&2; fail=1; }
  "$W/enc.elf" "$D/divsqrt_sm$a.tsv" >"$W/dsw$a.words" || { echo "FAIL: Sounio encoder refused the sm_$a divsqrt program" >&2; fail=1; }
  for who in dtw dsw; do
    if ! cmp -s "$W/$who$a.words" "$D/divsqrt_sm$a.words"; then
      echo "FAIL: $who sm_$a words differ from tests/oracles/sass/divsqrt_sm$a.words" >&2
      fail=1
    fi
  done
done
# the allowlist check itself must refuse a value outside the list (control: 0x7f1 is not listed)
sed '1s/ 0x7ed$/ 0x7f1/' "$D/rmsnorm_sm89.tsv" >"$W/badctl.tsv"
if ctrl_check "$W/badctl.tsv" 2>/dev/null; then echo "FAIL: ctrl_check accepted an unlisted control word" >&2; fail=1; fi
if grep -qE '\b(MUFU|FCHK|CALL)' "$D"/rmsnorm_nvdisasm_sm*.txt "$D"/divsqrt_nvdisasm_sm*.txt; then echo "FAIL: vendor-sequence instruction in the program listing" >&2; fail=1; fi
"$W/twin" check 200000 >"$W/check.txt" || { cat "$W/check.txt" >&2; echo "FAIL: div/sqrt interpreter check" >&2; fail=1; }

# the ioctl runtime: builds (its struct layouts are static_assert-ed in nv_rm_abi.hpp), includes no
# NVIDIA header and loads no NVIDIA library, and refuses an unsupported arch before touching a device
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/nvio" "$D/nv_ioctl_rmsnorm.cpp" || { echo "FAIL: nv_ioctl_rmsnorm does not build" >&2; fail=1; }
if grep -hE '^\s*#\s*include' "$D/nv_ioctl_rmsnorm.cpp" "$D/nv_rm_abi.hpp" | grep -vE '<[a-z_/]+(\.h)?>|"nv_rm_abi\.hpp"' | grep -q .; then
  echo "FAIL: the ioctl runtime includes a header other than the C/C++ library and nv_rm_abi.hpp" >&2; fail=1
fi
if grep -E 'dlopen|#include *<cuda' "$D/nv_ioctl_rmsnorm.cpp" | grep -q .; then echo "FAIL: the ioctl runtime opens or includes CUDA" >&2; fail=1; fi
if [[ -x "$W/nvio" ]]; then
  r=0; "$W/nvio" "$D/rmsnorm_sm89.words" 80 /dev/null >/dev/null 2>&1 || r=$?
  [[ $r -eq 2 || $r -eq 6 ]] || { echo "FAIL: nv_ioctl_rmsnorm did not refuse sm_80 (exit $r)" >&2; fail=1; }  # refusal-classifier-exempt: not a compiler; the runtime must exit exactly 2 or 6, so a crash (139) or timeout cannot pass
fi
bash "$ROOT/scripts/silicon/kir0_rmsnorm_ioctl.sh" --selftest >/dev/null || { echo "FAIL: kir0_rmsnorm_ioctl.sh --selftest" >&2; fail=1; }
# the div/sqrt sweep runner: same runtime rules (no NVIDIA header, no CUDA library), refuses an
# unsupported arch, and its job generator's summary check fails the job on any mismatch
g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/nvds" "$D/nv_ioctl_divsqrt.cpp" || { echo "FAIL: nv_ioctl_divsqrt does not build" >&2; fail=1; }
if grep -hE '^\s*#\s*include' "$D/nv_ioctl_divsqrt.cpp" | grep -vE '<[a-z_/]+(\.h)?>|"nv_rm_abi\.hpp"' | grep -q .; then
  echo "FAIL: nv_ioctl_divsqrt includes a header other than the C/C++ library and nv_rm_abi.hpp" >&2; fail=1
fi
if grep -E 'dlopen|#include *<cuda' "$D/nv_ioctl_divsqrt.cpp" | grep -q .; then echo "FAIL: nv_ioctl_divsqrt opens or includes CUDA" >&2; fail=1; fi
if [[ -x "$W/nvds" ]]; then
  r=0; "$W/nvds" "$D/divsqrt_sm89.words" 80 >/dev/null 2>&1 || r=$?
  [[ $r -eq 2 || $r -eq 6 ]] || { echo "FAIL: nv_ioctl_divsqrt accepted sm_80 (exit $r)" >&2; fail=1; }  # refusal-classifier-exempt: not a compiler; the runtime must exit exactly 2 or 6, so a crash (139) or timeout cannot pass
fi
bash "$ROOT/scripts/silicon/kir0_divsqrt_ioctl.sh" --selftest >/dev/null || { echo "FAIL: kir0_divsqrt_ioctl.sh --selftest" >&2; fail=1; }

# refusals: the mutants of the gfx1201 gate, refused by the SASS lowering too
refused=0; total=0
mutant() {
  total=$((total + 1))
  perl -0pe "$2" "$K/rmsnorm.kir" >"$W/m.kir"
  if cmp -s "$W/m.kir" "$K/rmsnorm.kir"; then echo "FAIL: mutant '$1' did not change the file" >&2; fail=1; return; fi
  local r=0; "$W/kir0sass.elf" "$W/m.kir" 89 >"$W/m.out" 2>&1 || r=$?
  if [[ $r -eq 1 ]]; then refused=$((refused + 1)); else echo "FAIL: mutant '$1' not refused (exit $r)" >&2; fail=1; fi
}
grep -E '^mutant ' "$ROOT/scripts/ci/kir0_gfx1201_gate.sh" >"$W/mutants.sh"
[[ "$(wc -l <"$W/mutants.sh")" -ge 50 ]] || { echo "FAIL: fewer than 50 mutants found" >&2; fail=1; }
# shellcheck disable=SC1090
source "$W/mutants.sh"
if (( fail )); then exit 1; fi
n75=$(wc -l <"$D/rmsnorm_sm75.tsv"); n89=$(wc -l <"$D/rmsnorm_sm89.tsv")
echo "PASS: kir rmsnorm -> SASS == golden (sm_75 $n75, sm_89 $n89 instructions), Sounio == C++ twin for program and words, control words allowlisted, $(head -1 "$W/check.txt" | cut -c1-120); $refused/$total refusals"
