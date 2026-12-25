#!/usr/bin/env bash
# Isolated compiler invocations, same checkout and host, explicit soft stack limit.
set -eo pipefail
job=$(realpath "$1")
out=$(realpath -m "$2")
mkdir "$out"
ulimit -c 0
export SOUNIO_HOST_OS=Linux SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1
src=tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio
printf 'compiler\tstack_kib\tcompile_rc\tprogram_rc\tmarker\n'
for stack in 524288 1048576; do
    for elf in gen1 fp/madaros.gen2; do
        base="$out/${elf##*/}-$stack"
        rc=0
        (ulimit -Ss "$stack"; export MADAROS_STACK_KB="$stack"; exec "$job/$elf" "$src" -o "$base.elf") > "$base.log" 2>&1 || rc=$?
        program=skip
        marker=absent
        if [[ $rc == 0 && -s $base.elf ]]; then
            chmod +x "$base.elf"
            program=0
            "$base.elf" > "$base.out" 2>&1 || program=$?
            if grep -Fxq 'ADR037_R3_SILICON_DUAL_PTX PASS' "$base.out"; then marker=pass; fi
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "${elf##*/}" "$stack" "$rc" "$program" "$marker"
    done
done
