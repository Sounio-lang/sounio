#!/usr/bin/env bash
# Structural regression only. Run driver.cpp against both PTX files for device evidence.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=${1:?usage: emit-gate.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$root"
./bin/souc info > "$out/compiler-info.txt" 2>&1
for fixture in unsigned_words unsigned_words64; do
 ./bin/souc check "tests/gpu/typed_memory/$fixture.sio" > "$out/$fixture.check.log" 2>&1
 ./bin/souc build "tests/gpu/typed_memory/$fixture.sio" --backend gpu --gpu-target cuda-sm80 -o "$out/$fixture.ptx" > "$out/$fixture.build.log" 2>&1
 test -s "$out/$fixture.ptx"
 if grep -Eq '(ld|st)\.global\.f(32|64)|%f[0-9]' "$out/$fixture.ptx"; then
  echo "FAIL: integer memory used a floating opcode/register: $fixture" >&2
  exit 1
 fi
 grep -Fq '.target sm_80' "$out/$fixture.ptx"
done
grep -Eq 'ld\.global\.u32 %r[0-9]+' "$out/unsigned_words.ptx"
grep -Eq 'st\.global\.u32 .*%r[0-9]+' "$out/unsigned_words.ptx"
grep -Eq 'st\.global\.u64 .*%rd[0-9]+' "$out/unsigned_words.ptx"
grep -Eq 'cvt\.u64\.u32 %rd[0-9]+, %r[0-9]+' "$out/unsigned_words.ptx"
grep -Eq 'ld\.global\.u64 %rd[0-9]+' "$out/unsigned_words64.ptx"
grep -Eq 'st\.global\.u64 .*%rd[0-9]+' "$out/unsigned_words64.ptx"
grep -Eq 'st\.global\.u32 .*%r[0-9]+' "$out/unsigned_words64.ptx"
grep -Eq 'cvt\.u32\.u64 %r[0-9]+, %rd[0-9]+' "$out/unsigned_words64.ptx"
echo 'PASS: unsigned global memory and cast source types (emission only)'
