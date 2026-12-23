#!/bin/bash
# From a clean measured checkout. Keep the prior evidence harnesses immutable.
set -eo pipefail
pin=4ec1ea868710b15dab8b18ea81f29020799858b6
job=$(realpath "$1")
lab=$(realpath "$2")
run=$(realpath "$3")
out=$(realpath -m "$4")
mkdir "$out"
test "$(git rev-parse HEAD)" = "$pin"
sed "s/^pin=.*/pin=$pin/;s/^echo HR_C3_REPLAY_PASS/echo HR_C6_BOOTSTRAP_REPLAY_PASS/" docs/evidence/hr-c3/replay.sh > "$out/replay.sh"
bash "$out/replay.sh" "$job" "$lab" "$out/rebuilt"
export MADAROS_RAW_BIN="$job/fp/madaros.gen2" SOUNIO_MADAROS_BIN="$job/fp/madaros.gen2"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
for f in hr63_reversible_batch hr102_accumulator hr120_recover; do
    "$SOUC_BIN" compile "examples/fpga/$f.sio" -t fpga-u250 -o "$out/$f.cpp"
done
python3 -B docs/evidence/hr-c5/verify.py "$lab" "$run" "$out" | cmp - docs/evidence/hr-c5/results.json
echo HR_C6_PHYSICAL_ARCHIVE_PASS
