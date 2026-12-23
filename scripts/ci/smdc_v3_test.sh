#!/bin/bash
set -euo pipefail
r=$1
export SOUNIO_MODULE_IR_CACHE_TRACE=1 SOUNIO_SMDC_TEST_POLICY=refuse-fixture
fixture=$PWD/tests/multimodule/madaros_imported_call_arity_13_main.sio
export SOUNIO_MODULE_IR_CACHE_DIR=$PWD/cache
mkdir cache
run() {
    local rc=0
    { time "$1" compile "$2" -o "$r/$3.elf" > "$r/$3.log" 2>&1 || rc=$?; } 2>"$r/$3.time"
    echo "$rc" > "$r/$3.status"
    echo "$3 $rc"
    if [[ $3 == reject* ]]; then
        [[ $rc == 1 && ! -e $r/$3.elf ]]
        grep SMDC_TEST_POLICY_REFUSAL "$r/$3.log"
    else
        [[ $rc == 0 ]]
        sha256sum "$r/$3.elf"
    fi
}
run "$r/A" "$fixture" populate
run "$r/A" "$fixture" warm
grep 'hit mode=frontend' "$r/warm.log"
receipt=$(find cache -name '*.smdc_tc' -print -quit)
mv "$receipt" "$r/withheld.tc"
run "$r/A" "$fixture" missingReceipt
if grep -q 'hit mode=frontend' "$r/missingReceipt.log"; then exit 1; fi
cmp "$r/populate.elf" "$r/missingReceipt.elf"
SOUNIO_MODULE_IR_CACHE_DIR='' run "$r/B" "$fixture" rejectCold
run "$r/B" "$fixture" rejectFE
SOUNIO_MODULE_FE_CACHE=0 run "$r/B" "$fixture" rejectTC
unset SOUNIO_SMDC_TEST_POLICY
run "$r/B" "$fixture" compatibleIR
grep 'module_tc_cache: hits=0 misses=3' "$r/compatibleIR.log"
grep 'hit mode=into_acc' "$r/compatibleIR.log"
cmp "$r/populate.elf" "$r/compatibleIR.elf"
echo INTEROP_OK
main=$PWD/self-hosted/compiler/main.sio
for version in v2 v3; do
    compiler=$r/A
    if [[ $version == v2 ]]; then compiler=$r/V2; fi
    export SOUNIO_MODULE_IR_CACHE_DIR=$PWD/$version
    mkdir "$version"
    run "$compiler" "$main" "$version-cold"
    for i in 1 2 3; do
        run "$compiler" "$main" "$version-warm$i"
        grep 'hit mode=frontend' "$r/$version-warm$i.log"
        cmp "$r/$version-cold.elf" "$r/$version-warm$i.elf"
    done
done
cmp "$r/v2-cold.elf" "$r/v3-cold.elf"
echo BENCH_OK
