#!/bin/bash
#SBATCH --job-name=hr-c6-corpus
#SBATCH --partition=cpu-hpc
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
#SBATCH --gres=none
#SBATCH --nodelist=r740b-r740b-proxmox
set -eo pipefail
root=$1
job=$2
out="$root/$SLURM_JOB_ID"
mkdir "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home" TMPDIR="$work/temp" LC_ALL=C
mkdir "$HOME" "$TMPDIR"
ulimit -Ss 1048576
git init -q "$work/src"
cd "$work/src"
pin=$(head -1 "$root/$job/identity")
echo "$pin" > .git/shallow
git index-pack --stdin < "$root/source.pack"
git -c advice.detachedHead=false checkout -q --detach "$pin"
git rev-parse HEAD HEAD^{tree} |cmp - "$root/$job/identity"
cp "$root/$job/gen1" "$work/gen1"
echo "$(awk '{print $1}' "$root/$job/gen1.sha256")  $work/gen1" | sha256sum -c -
export SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export MADAROS_RAW_BIN="$work/gen1" SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_TEST_SOUC_BIN="$work/gen1" SOUNIO_MADAROS_BIN="$work/gen1"
export SOUNIO_TEST_RESULTS_DIR="$work/results"
file=tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio
echo "$file" > "$work/list"
for label in default extended large; do
    if [[ $label == extended ]]; then echo 120 > "$file.timeout"; fi
    if [[ $label == large ]]; then rm "$file.timeout"; export MADAROS_STACK_KB=4194304; fi
    export SOUNIO_TEST_RESULTS_DIR="$work/$label"
    bash scripts/run_sio_test_suite.sh --test-list "$work/list" --jobs 1 --verbose > "$out/$label.log" 2>&1 || true
    cat "$work/$label"/result_*.json | tee "$out/$label.json"
done
