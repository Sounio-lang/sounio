#!/usr/bin/env bash
# scripts/ci/sass_encoder_gate.sh
#
# NVIDIA SASS encoder gate (sm_75 Turing, sm_89 Ada, sm_90a Hopper; first subset), diversity rule: the
# Sounio encoder (self-hosted/gpu/sass_encode.sio, compiled by Madaros) and the independent
# C++23 twin (tests/oracles/sass/encode_twin.cpp) must both reproduce, word for word,
# tests/oracles/sass/expected_words.txt for tests/oracles/sass/corpus.tsv, and both must
# refuse every line of negative.tsv, and agree on grammar_equiv.tsv (one input grammar: exact TAB
# columns, single-SPACE values, optional -, decimal or lowercase 0x hex, a leading 0 is decimal).
#
# Where expected_words.txt comes from: the twin's output on the corpus, accepted only after
# NVIDIA nvdisasm 13.2 disassembled every word back to the instruction the fields denote
# (tests/oracles/sass/nvdisasm_sm75.txt, nvdisasm_sm89.txt; tests/oracles/sass/README.md).
# nvdisasm is a measurement tool only: it is not installed in CI and not part of any build.
#
#   --selftest   mutate the Sounio encoder (predicate-destination field one bit low) and
#                require the gate to catch it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/sass"
SOUC="${SOUC:-$ROOT/bin/souc}"
SIO="$ROOT/self-hosted/gpu/sass_encode.sio"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

selftest=0
[[ "${1:-}" == "--selftest" ]] && selftest=1
if (( selftest )); then
  sed 's/if str_eq(f, "pd") { return 81 }/if str_eq(f, "pd") { return 80 }/' "$SIO" >"$W/mutant.sio"
  grep -q 'if str_eq(f, "pd") { return 80 }' "$W/mutant.sio" || { echo "sass selftest: mutation not applied" >&2; exit 1; }
  SIO="$W/mutant.sio"
fi

g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/twin" "$D/encode_twin.cpp"
# The verb form selects Madaros (the positional form would route to the lean_single seed).
if ! SOUNIO_SOUC_ENGINE=madaros "$SOUC" compile "$SIO" -o "$W/enc.elf" >"$W/souc.log" 2>&1; then
  tail -20 "$W/souc.log" >&2
  echo "FAIL: Madaros could not compile the SASS encoder" >&2
  exit 1
fi
if ! grep -q '^Madaros v' "$W/souc.log"; then
  tail -20 "$W/souc.log" >&2
  echo "FAIL: the SASS encoder was not compiled by Madaros" >&2
  exit 1
fi
chmod +x "$W/enc.elf"

fail=0
hard=0
rt=0; rs=0
"$W/twin" "$D/corpus.tsv" >"$W/twin.txt" || rt=$?
"$W/enc.elf" "$D/corpus.tsv" >"$W/sio.txt" || rs=$?
if [[ $rt -ne 0 || $rs -ne 0 ]]; then
  echo "FAIL: positive corpus did not exit 0 (twin=$rt sio=$rs)" >&2
  hard=1
fi
# An unreadable input is exit 2, never an empty encoding (missing path, directory, empty file,
# unreadable regular file run unprivileged, FIFO with no writer under a timeout).
: >"$W/empty.tsv"
cp "$D/corpus.tsv" "$W/noread.tsv"
chmod 000 "$W/noread.tsv"
mkfifo "$W/fifo.tsv"
runas=()
if [[ $(id -u) -eq 0 ]]; then
  runas=(setpriv --reuid=65534 --regid=65534 --clear-groups)
  chmod 755 "$W"
fi
for bad_in in "$W/does-not-exist.tsv" "$W" "$W/empty.tsv" "$W/noread.tsv" "$W/fifo.tsv"; do
  mt=0; ms=0
  timeout 20 ${runas[@]+"${runas[@]}"} "$W/twin" "$bad_in" >/dev/null 2>&1 || mt=$?
  timeout 20 ${runas[@]+"${runas[@]}"} "$W/enc.elf" "$bad_in" >/dev/null 2>&1 || ms=$?
  if [[ $mt -ne 2 || $ms -ne 2 ]]; then
    echo "FAIL: unreadable input $bad_in not refused with exit 2 (twin=$mt sio=$ms)" >&2
    hard=1
  fi
done
for who in twin sio; do
  if ! cmp -s "$W/$who.txt" "$D/expected_words.txt"; then
    echo "FAIL: $who words differ from expected_words.txt:" >&2
    diff "$D/expected_words.txt" "$W/$who.txt" | head -10 >&2 || true
    fail=1
  fi
done

refused=0
total=0
while IFS= read -r line; do
  [[ -n "$line" && "$line" != \#* ]] || continue
  total=$((total + 1))
  printf '%s\n' "$line" >"$W/one.tsv"
  t=0; s=0
  "$W/twin" "$W/one.tsv" >/dev/null 2>&1 || t=$?
  "$W/enc.elf" "$W/one.tsv" >/dev/null 2>&1 || s=$?
  if [[ $t -eq 1 && $s -eq 1 ]]; then
    refused=$((refused + 1))
  else
    echo "FAIL: not refused (twin=$t sio=$s): $line" >&2
    fail=1
  fi
done <"$D/negative.tsv"

# Shared numeric grammar: both encoders must give the same words on grammar_equiv.tsv, and
# the lines that spell one value differently must encode alike (010 == 10, 09 == 9: decimal,
# never octal; 0x10 == 16; arch 089 == 0x59 == 89).
t=0; s=0
"$W/twin" "$D/grammar_equiv.tsv" >"$W/eq_twin.txt" 2>/dev/null || t=$?
"$W/enc.elf" "$D/grammar_equiv.tsv" >"$W/eq_sio.txt" 2>/dev/null || s=$?
if [[ $t -ne 0 || $s -ne 0 ]] || ! cmp -s "$W/eq_twin.txt" "$W/eq_sio.txt"; then
  echo "FAIL: grammar_equiv.tsv: encoders disagree (twin=$t sio=$s)" >&2
  diff "$W/eq_twin.txt" "$W/eq_sio.txt" | head -10 >&2 || true
  fail=1
else
  mapfile -t eq <"$W/eq_sio.txt"
  if [[ ${#eq[@]} -ne 8 || "${eq[0]}" != "${eq[1]}" || "${eq[2]}" != "${eq[3]}" \
        || "${eq[4]}" != "${eq[5]}" || "${eq[5]}" != "${eq[6]}" || "${eq[6]}" != "${eq[7]}" \
        || "${eq[0]}" == "${eq[2]}" || "${eq[0]}" == "${eq[4]}" ]]; then
    echo "FAIL: grammar_equiv.tsv: spellings of one value encode differently" >&2
    fail=1
  fi
fi

if (( hard )); then exit 1; fi
n=$(wc -l <"$D/expected_words.txt")
if (( selftest )); then
  if (( fail )); then
    echo "PASS (selftest): the predicate-destination mutant of the Sounio encoder is caught"
    exit 0
  fi
  echo "FAIL (selftest): the predicate-destination mutant survived the gate" >&2
  exit 1
fi
if (( fail )); then exit 1; fi
echo "PASS: Sounio SASS encoder == C++23 twin == expected words on $n instructions (sm_75 + sm_89 + sm_90a); $refused/$total refusals"
