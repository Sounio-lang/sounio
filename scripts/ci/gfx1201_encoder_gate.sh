#!/usr/bin/env bash
# scripts/ci/gfx1201_encoder_gate.sh
#
# gfx1201 (AMD RDNA4) encoder gate, diversity rule: the Sounio emitter
# (self-hosted/gpu/amdgpu_gfx1201_encode.sio, compiled by Madaros) and the
# independent C++23 twin (tests/oracles/gfx1201/encode_twin.cpp) must both
# reproduce, byte for byte, the words LLVM 20 llvm-mc -mcpu=gfx1201 emits for
# tests/oracles/gfx1201/corpus.tsv (expected_llvm20.txt), and both must refuse
# every line of negative.tsv. The Lean specification (Det.Gfx1201) is held to the
# same words by `oracle_corpus_words` in the Lean Proofs job.
#
#   --selftest   mutate the Sounio emitter (GLOBAL OP back to [20:13], the PDF
#                erratum) and require the gate to catch it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
D="$ROOT/tests/oracles/gfx1201"
SOUC="${SOUC:-$ROOT/bin/souc}"
SIO="$ROOT/self-hosted/gpu/amdgpu_gfx1201_encode.sio"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT

selftest=0
[[ "${1:-}" == "--selftest" ]] && selftest=1
if (( selftest )); then
  sed 's/c \* 16384 + 238/c * 8192 + 238/' "$SIO" >"$W/mutant.sio"
  grep -q 'c \* 8192 + 238' "$W/mutant.sio" || { echo "gfx1201 selftest: mutation not applied" >&2; exit 1; }
  SIO="$W/mutant.sio"
fi

g++ -std=c++23 -O2 -Wall -Wextra -Werror -o "$W/twin" "$D/encode_twin.cpp"
# The verb form selects Madaros; the positional `souc SRC OUT` form would route to
# the lean_single bootstrap engine (bin/souc), which is not the production compiler.
if ! SOUNIO_SOUC_ENGINE=madaros "$SOUC" compile "$SIO" -o "$W/enc.elf" >"$W/souc.log" 2>&1; then
  tail -20 "$W/souc.log" >&2
  echo "FAIL: Madaros could not compile the gfx1201 emitter" >&2
  exit 1
fi
if ! grep -q '^Madaros v' "$W/souc.log"; then
  tail -20 "$W/souc.log" >&2
  echo "FAIL: the gfx1201 emitter was not compiled by Madaros" >&2
  exit 1
fi
chmod +x "$W/enc.elf"

fail=0
hard=0
# Both encoders must exit 0 on the positive corpus: words printed before a
# nonzero exit do not count as a successful encoding (also in --selftest).
rt=0; rs=0
"$W/twin" "$D/corpus.tsv" >"$W/twin.txt" || rt=$?
"$W/enc.elf" "$D/corpus.tsv" >"$W/sio.txt" || rs=$?
if [[ $rt -ne 0 || $rs -ne 0 ]]; then
  echo "FAIL: positive corpus did not exit 0 (twin=$rt sio=$rs)" >&2
  hard=1
fi
# An input that cannot be read is an I/O failure, exit 2, never a successful
# empty encoding: a missing path, a directory, an empty file, and a regular file
# without read permission (stat succeeds on it; native read_file then returns
# nothing), and a FIFO with no writer (opening it blocks; timeout 20 turns a hang
# into exit 124). The unreadable case must run unprivileged, since root reads any file.
: >"$W/empty.tsv"
cp "$D/corpus.tsv" "$W/noread.tsv"
chmod 000 "$W/noread.tsv"
mkfifo "$W/fifo.tsv"  # no writer: opening it would block, so it must be refused before opening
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
  if ! cmp -s "$W/$who.txt" "$D/expected_llvm20.txt"; then
    echo "FAIL: $who words differ from the llvm-mc oracle:" >&2
    diff "$D/expected_llvm20.txt" "$W/$who.txt" | head -10 >&2 || true
    fail=1
  fi
done

refused=0
total=0
while IFS= read -r line; do
  [[ -n "$line" ]] || continue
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

# Runtime and I/O failures fail the gate in every mode, --selftest included.
if (( hard )); then exit 1; fi
n=$(wc -l <"$D/expected_llvm20.txt")
if (( selftest )); then
  if (( fail )); then
    echo "PASS (selftest): the GLOBAL OP mutant of the Sounio emitter is caught"
    exit 0
  fi
  echo "FAIL (selftest): the GLOBAL OP mutant survived the gate" >&2
  exit 1
fi
if (( fail )); then exit 1; fi
echo "PASS: Sounio emitter == C++23 twin == llvm-mc on $n instructions; $refused/$total refusals"
