#!/bin/bash
# Use both gen1 binaries on the same imported fixture and source paths.
set -eo pipefail
main=$(realpath "$1")
integrated=$(realpath "$2")
out=$(realpath -m "$3")
mkdir "$out"
export SOUNIO_STDLIB_PATH=$PWD/stdlib SOUNIO_MODULE_IR_CACHE_TRACE=1
fixture=$PWD/tests/multimodule/madaros_imported_call_arity_13_main.sio
for first in main integrated; do
    second=main
    if [[ $first == main ]]; then second=integrated; fi
    export SOUNIO_MODULE_IR_CACHE_DIR=$out/$first
    mkdir "$out/$first"
    for step in first second warm; do
        which=$second
        if [[ $step == first ]]; then which=$first; fi
        file=$out/$first-$step
        "${!which}" compile "$fixture" -o "$file.elf" >"$file.log" 2>&1
        if [[ $step == warm ]]; then
            grep -q 'hit mode=frontend' "$file.log"
        else
            if grep -q 'hit mode=' "$file.log"; then exit 1; fi
            grep -q "module_tc_cache: hits=0 misses=3" "$file.log"
        fi
        "$file.elf" | grep -Fx MADAROS_IMPORTED_CALL_ARITY_13_OK
        sha256sum "$file.elf"
    done
    cmp "$out/$first-second.elf" "$out/$first-warm.elf"
done
cmp "$out/main-first.elf" "$out/integrated-second.elf"
cmp "$out/integrated-first.elf" "$out/main-second.elf"
echo HR_C6_CACHE_PASS
