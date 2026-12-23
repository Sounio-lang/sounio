#!/bin/bash
#SBATCH --job-name=hr-close-suite
#SBATCH --partition=cpu-hpc
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
#SBATCH --gres=none
#SBATCH --nodelist=gpuorangefs-multi-r740-proxmox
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
cp "$root/adr037_r3_sol_forensic_dual_ptx.sio" tests/gpu/
sha256sum tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio
cp "$root/$job/gen1" "$work/gen1"
echo "$(awk '{print $1}' "$root/$job/gen1.sha256")  $work/gen1" | sha256sum -c -
export SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export MADAROS_RAW_BIN="$work/gen1" SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_TEST_SOUC_BIN="$work/gen1" SOUNIO_MADAROS_BIN="$work/gen1"
export SOUNIO_TEST_RESULTS_DIR="$work/results"
rc=0
bash scripts/run_sio_test_suite.sh --format junit --jobs 4 > "$out/corpus.log" 2>&1 || rc=$?
cat "$work/results"/result_*.json > "$out/corpus.jsonl"
echo "$rc" > "$out/rc"
tail -22 "$out/corpus.log"
if [[ -f tests/gpu/adr037_r3_sol_forensic_dual_ptx.sio ]]; then
    export SOUNIO_TEST_RESULTS_DIR="$work/focus" MADAROS_STACK_KB=4194304
    bash scripts/run_sio_test_suite.sh --jobs 4 --verbose --test-list "$root/focus.list" >"$out/focus.log" 2>&1
    cat "$work/focus"/result_*.json > "$out/focus.jsonl"
fi
