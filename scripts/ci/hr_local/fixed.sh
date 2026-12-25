#!/bin/bash
# Run inside a CPU build allocation with the current Gen1 as MADAROS_BIN.
set -euo pipefail
ulimit -Ss 1048576
ulimit -c 0
out=$(realpath "$1")
test -x "$MADAROS_BIN"
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
export SOUNIO_MADAROS_FP_DIR="$out/fp" SOUNIO_MADAROS_FP_EXPECT=fixpoint
export SOUNIO_MADAROS_FP_MIN_INTO_ACC_DONE=122 SOUNIO_MADAROS_FP_SRC=self-hosted/compiler/main.sio
mkdir "$out/fp"
bash scripts/ci/madaros_fixed_point_gate.sh > "$out/gate.log" 2>&1
grep -F MADAROS_FIXED_POINT_OK "$out/gate.log"
cmp "$out/fp/madaros.gen2" "$out/fp/madaros.gen3"
sha256sum "$MADAROS_BIN" "$out/fp"/madaros.gen{2,3}
# The launcher limits address space independently of the Slurm allocation.
export MADAROS_VMEM_LIMIT_KB=${MADAROS_VMEM_LIMIT_KB:-67108864}
for compiler in "$MADAROS_BIN" "$out/fp/madaros.gen2"; do
    dest="$out/${compiler##*/}-emit"
    mkdir "$dest"
    export SOUNIO_MADAROS_BIN="$compiler" MADAROS_RAW_BIN="$compiler"
    bash scripts/ci/hr_local/targets.sh "$dest/check" > "$dest/targets.log" 2>&1
    grep HR_NATIVE_TARGETS_PASS "$dest/targets.log"
    for d in 16 32; do
        name=reversible_clinical
        if [[ $d == 32 ]]; then name=r5_pathion32; fi
        for dir in fwd inv; do
            top=hr${d}_$dir
            "$compiler" compile "examples/fpga/adr037_${name}_u250.sio" -t "fpga-u250-resident-$dir" \
                -o "$dest/$top.cpp" > "$dest/$top.log" 2>&1
            grep -Fx "SIO_FPGA_RESIDENT_OK $dir" "$dest/$top.log"
        done
    done
    (cd "$dest" && sha256sum hr*.cpp) | tee "$dest/sources.sha256"
done
cmp "$out/${MADAROS_BIN##*/}-emit/sources.sha256" "$out/madaros.gen2-emit/sources.sha256"
echo HR_NATIVE_FIXED_PASS
