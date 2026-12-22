#!/bin/bash
#SBATCH --job-name=hr-c2-replay
#SBATCH --partition=cpu-hpc
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
#SBATCH --mem=20G
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
set -eo pipefail
root=$1
out="$root/$SLURM_JOB_ID"
mkdir "$out"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
ulimit -Ss 1048576
export HOME="$tmp/home" SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
mkdir "$HOME"
(cd "$root" && sha256sum -c inputs.sha256)
if [[ ${2:-} == high ]]; then export MADAROS_STACK_KB=4194304; fi
while read -r variant archive compiler sha; do
    if [[ ${2:-} == high && $variant == main ]]; then continue; fi
    mkdir "$tmp/$variant"
    cd "$tmp/$variant"
    tar xzf "$archive"
    tar xf "$root/data.tar"
    cp "$compiler" "$tmp/$variant.elf"
    echo "$sha  $tmp/$variant.elf" |sha256sum -c -
    export MADAROS_RAW_BIN="$tmp/$variant.elf" SOUNIO_STDLIB_PATH="$PWD/stdlib"
    export SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN" SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN"
    for group in data lane; do
        if [[ $variant == main && $group == lane ]]; then continue; fi
        if [[ ${2:-} == high && $group == data ]]; then continue; fi
        rc=0
        results="$tmp/$variant-$group"
        SOUNIO_TEST_RESULTS_DIR="$results" bash scripts/run_sio_test_suite.sh --test-list "$root/$group.list" \
            --jobs 4 --verbose > "$out/$variant-$group.log" 2>&1 </dev/null || rc=$?
        cat "$results"/result_*.json >"$out/$variant-$group.jsonl"
        echo "$variant $group rc=$rc $(wc -l < "$out/$variant-$group.jsonl")"
    done
done <"$root/variants"
