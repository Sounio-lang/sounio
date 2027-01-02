#!/usr/bin/env bash
# Run only in an allocated NVIDIA GPU worker. Absence of a device is a failure.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=${1:?usage: device-gate.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$root"
bash tests/gpu/typed_memory/emit-gate.sh "$out"
if [[ -n "${SOUNIO_TYPED_MEMORY_DRIVER_DIR:-}" ]]; then
 cp "$SOUNIO_TYPED_MEMORY_DRIVER_DIR/driver32" "$out/driver32"
 cp "$SOUNIO_TYPED_MEMORY_DRIVER_DIR/driver64" "$out/driver64"
 test -x "$out/driver32"
 test -x "$out/driver64"
else
"${CXX:-c++}" -std=c++23 -O2 -Wall -Wextra -Werror tests/gpu/typed_memory/driver.cpp -ldl -o "$out/driver32"
"${CXX:-c++}" -std=c++23 -O2 -Wall -Wextra -Werror -DTEST_U64 tests/gpu/typed_memory/driver.cpp -ldl -o "$out/driver64"
fi
for width in 32 64; do
 fixture=unsigned_words
 if [ "$width" = 64 ]; then fixture=unsigned_words64; fi
 "$out/driver$width" "$out/$fixture.ptx" > "$out/$fixture.device.log" 2>&1
 cat "$out/$fixture.device.log"
 for mutation in wrong_index no_store; do
  mutant="$out/$fixture-$mutation.sio"
  case "$mutation" in
   wrong_index) sed 's/= src\[tid as usize\]/= src[(tid + 1) as usize]/g' "tests/gpu/typed_memory/$fixture.sio" > "$mutant" ;;
   no_store) sed '/dst\[tid as usize\] =/d' "tests/gpu/typed_memory/$fixture.sio" > "$mutant" ;;
  esac
  ./bin/souc check "$mutant" > "$mutant.check.log" 2>&1
  ./bin/souc build "$mutant" --backend gpu --gpu-target cuda-sm80 -o "$mutant.ptx" > "$mutant.build.log" 2>&1
  set +e
  "$out/driver$width" "$mutant.ptx" > "$mutant.device.log" 2>&1
  rc=$?
  set -e
  cat "$mutant.device.log"
  test "$rc" = 2
  grep -q '^MISMATCH ' "$mutant.device.log"
 done
done
echo 'PASS: device values, guards, source preservation, and mutation controls'
