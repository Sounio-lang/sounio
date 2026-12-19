#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=normal
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/instruction-gaps
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/instruction-gaps/results/%x-%j.log
#SBATCH -J gaps-ref
set -euo pipefail
D=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
tar xf "$D/../.gaps-lean.tar"
export PATH=/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH
(
cd formal/lean4/det
export LEAN_PATH=$PWD
for m in Core Theorems Binary32; do lean -o Det/$m.olean Det/$m.lean; done
lean --run Det/Binary32Check.lean selftest
for mode in after before; do
    rc=0
    lean --run Det/Binary32Check.lean "$mode" "$D/results/gb10.txt" > "$D/results/$mode.txt" || rc=$?
    echo "$mode rc=$rc"
    if [[ $mode == after ]]; then [[ $rc == 0 ]]; else [[ $rc == 1 ]]; fi
    grep '^summary' "$D/results/$mode.txt"
done
grep -q "^summary after: mismatches=0 " "$D/results/after.txt"
grep -q "^summary before: mismatches=904 " "$D/results/before.txt"
)
