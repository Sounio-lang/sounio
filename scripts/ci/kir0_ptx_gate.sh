#!/usr/bin/env bash
# scripts/ci/kir0_ptx_gate.sh
#
# kir 0-draft -> PTX lowering gate (second kir0 backend, rmsnorm slice).
#
# Chain under test, Sounio compiled by Madaros:
#   self-hosted/gpu/kir/rmsnorm.kir --kir0_ptx.sio--> PTX module
# The module must equal the committed golden tests/oracles/kir0/rmsnorm_kir0.ptx (the file
# the silicon jobs run), and must satisfy the det@0 rules textually:
#   * every f32 arithmetic instruction carries .rn.ftz (no .approx, no .full, no default
#     rounding), cvt to f32 is .rn;
#   * the reduction butterfly is shfl.sync.bfly 16 8 4 2 1, in that order;
#   * there are as many selp to 0x7FC00000 (2143289344) as st.global.
# The lint is textual (instruction counts and order), not a dataflow check: it does not prove
# that the selp result is the register each store writes. That correspondence is held only by
# the golden equality, i.e. by review of the golden. The selftest mutants are caught by the gate
# as a whole (golden mismatch included), not necessarily by the lint line that targets them.
# The reader/checker is shared with kir0_gfx1201.sio: the two copies (state marker to
# emission marker) must be byte-identical, and every refusal mutant of kir0_gfx1201_gate.sh
# must be refused (exit 1) by the PTX lowering too.
#
#   --selftest   mutate the lowering (div.rn.ftz -> div.approx.ftz, then butterfly 16 -> 8)
#                and require the gate to catch each mutant.
#   (always) scripts/silicon/kir0_rmsnorm_ptx.sh --selftest: the job's reference-sha check
#                must fail the job on a mismatch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/kir0"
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

# shared reader region: from the `state` marker to the `emission` marker, exclusive
region() { awk '/^\/\/ -+ state \(numbers only\)$/ { f = 1 } /^\/\/ -+ emission$/ { f = 0 } f' "$1"; }

# lint: returns nonzero with messages if the module breaks a det@0 rule
lint() {
  local m="$1" bad=0
  if grep -nE '\.approx|\.full\.' "$m" >&2; then echo "FAIL: approximate instruction" >&2; bad=1; fi
  # every f32 arithmetic op: <op>.rn.ftz.f32
  if grep -nE '^\s*(add|sub|mul|fma|div|sqrt|rcp|rsqrt|mad)\.' "$m" | grep -E '\.f32 ' | grep -vE '\.rn\.ftz\.f32 ' >&2; then
    echo "FAIL: f32 arithmetic without .rn.ftz" >&2; bad=1
  fi
  if grep -nE '^\s*(ex2|lg2|sin|cos|tanh)\.' "$m" >&2; then echo "FAIL: transcendental instruction" >&2; bad=1; fi
  if grep -nE '^\s*cvt\.[a-z]*\.?f32\.' "$m" | grep -vE 'cvt\.rn\.f32\.' >&2; then echo "FAIL: cvt to f32 without .rn" >&2; bad=1; fi
  local ds
  ds="$(grep -oE 'shfl\.sync\.bfly\.b32 [^,]+, [^,]+, [0-9]+' "$m" | awk '{ print $NF }' | tr '\n' ' ')"
  if [[ "$ds" != "16 8 4 2 1 " ]]; then echo "FAIL: butterfly distances are '$ds', not 16 8 4 2 1" >&2; bad=1; fi
  local ns nc
  ns="$(grep -cE '^\s*st\.global\.' "$m" || true)"
  nc="$(grep -cE '^\s*selp\.b32 %r[0-9]+, 2143289344, ' "$m" || true)"
  if [[ "$ns" -eq 0 || "$ns" != "$nc" ]]; then echo "FAIL: $ns stores, $nc NaN canonicalisations" >&2; bad=1; fi
  return $bad
}

check_lowering() {  # lowering source; 0 = all checks pass
  local src="$1" fail=0
  compile "$src" "$W/kir0ptx.elf" || return 1
  local r=0
  "$W/kir0ptx.elf" "$K/rmsnorm.kir" >"$W/rms.ptx" || r=$?
  if [[ $r -ne 0 ]]; then echo "FAIL: lowering exited $r" >&2; return 1; fi
  if ! cmp -s "$W/rms.ptx" "$D/rmsnorm_kir0.ptx"; then
    echo "FAIL: module differs from tests/oracles/kir0/rmsnorm_kir0.ptx:" >&2
    diff "$D/rmsnorm_kir0.ptx" "$W/rms.ptx" | head -10 >&2 || true
    fail=1
  fi
  lint "$W/rms.ptx" || fail=1
  # the golden itself must pass the lint (a regenerated golden cannot smuggle a rule break)
  lint "$D/rmsnorm_kir0.ptx" || fail=1
  return $fail
}

if [[ "${1:-}" == "--selftest" ]]; then
  for mut in 's/"div\.rn\.ftz\.f32 "/"div.approx.ftz.f32 "/' 's/var d: i64 = 16/var d: i64 = 8/' 's/selp\.b32 ", rr/selp.b32 ", rr/; s/", 2143289344, "/", 2143289345, "/'; do
    perl -pe "$mut" "$K/kir0_ptx.sio" >"$W/mutant.sio"
    if cmp -s "$W/mutant.sio" "$K/kir0_ptx.sio"; then echo "FAIL (selftest): mutation '$mut' not applied" >&2; exit 1; fi
    if check_lowering "$W/mutant.sio" 2>/dev/null; then echo "FAIL (selftest): mutant '$mut' survived the gate" >&2; exit 1; fi
  done
  echo "PASS (selftest): approx-div, butterfly and NaN-constant mutants of the lowering are caught"
  exit 0
fi

fail=0
if ! cmp -s <(region "$K/kir0_gfx1201.sio") <(region "$K/kir0_ptx.sio"); then
  echo "FAIL: the reader/checker copies in kir0_gfx1201.sio and kir0_ptx.sio differ:" >&2
  diff <(region "$K/kir0_gfx1201.sio") <(region "$K/kir0_ptx.sio") | head -10 >&2 || true
  fail=1
fi
[[ "$(region "$K/kir0_ptx.sio" | wc -l)" -gt 500 ]] || { echo "FAIL: shared region markers not found" >&2; fail=1; }
check_lowering "$K/kir0_ptx.sio" || fail=1

# refusals: the mutants of the gfx1201 gate, refused by the PTX lowering too
refused=0; total=0
mutant() {
  total=$((total + 1))
  perl -0pe "$2" "$K/rmsnorm.kir" >"$W/m.kir"
  if cmp -s "$W/m.kir" "$K/rmsnorm.kir"; then echo "FAIL: mutant '$1' did not change the file" >&2; fail=1; return; fi
  local r=0; "$W/kir0ptx.elf" "$W/m.kir" >"$W/m.out" 2>&1 || r=$?
  if [[ $r -eq 1 ]]; then refused=$((refused + 1)); else echo "FAIL: mutant '$1' not refused (exit $r)" >&2; fail=1; fi
}
grep -E '^mutant ' "$ROOT/scripts/ci/kir0_gfx1201_gate.sh" >"$W/mutants.sh"
[[ "$(wc -l <"$W/mutants.sh")" -ge 50 ]] || { echo "FAIL: fewer than 50 mutants found" >&2; fail=1; }
# shellcheck disable=SC1090
source "$W/mutants.sh"
# the silicon job generator: its final reference-sha check must fail the job on a mismatch
bash "$ROOT/scripts/silicon/kir0_rmsnorm_ptx.sh" --selftest || fail=1
if (( fail )); then exit 1; fi
echo "PASS: kir rmsnorm -> PTX == golden ($(sha256sum "$D/rmsnorm_kir0.ptx" | cut -c1-16)), det@0 lint clean; $refused/$total refusals"
