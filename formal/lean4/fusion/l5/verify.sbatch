#!/bin/bash
#SBATCH --job-name=l5-round
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --acctg-freq=task=1
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/l5-rounding-bound/slurm-%j.out
set -euo pipefail
root=/orangefs/training/claude/l5-rounding-bound
cache=$root/../l5-joint
work=$(mktemp -d /tmp/l5-round.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
mkdir home lean
export HOME=$work/home PATH=$work/lean/bin:$PATH LEAN_NUM_THREADS=$SLURM_CPUS_PER_TASK
export GIT_ALLOW_PROTOCOL=file GIT_TERMINAL_PROMPT=0
unset LEAN_PATH LEAN_SRC_PATH LEAN_SYSROOT
tar xf "$cache/lean-4.33.0-linux.tar" -C lean
lean --version
tar xf "$cache/lake.tar"
tar xf "$root/project.tar"
cmp lean-toolchain .lake/packages/mathlib/lean-toolchain
while read -r package revision; do
    test "$(git -C ".lake/packages/$package" rev-parse HEAD)" = "$revision"
done < "$cache/revisions.txt"
hostname
sha256sum Rounding.lean cases.cpp RECEIPT.md
test "$(git -C .lake/packages/mathlib rev-parse HEAD)" = db584cd6d46c92f209a44c0f1c829460d327499d
lean --version | grep -F "version 4.33.0,"
lake env lean -DwarningAsError=true Rounding.lean | tee audit.txt
test "$(grep -c '^theorem ' Rounding.lean)" -gt 0
test "$(grep -c '^theorem ' Rounding.lean)" = "$(grep -c '^#print axioms ' Rounding.lean)"
! grep -Eq '\b(sorry|admit|axiom)\b' Rounding.lean
awk '/^theorem / {print $2}' Rounding.lean | sort > theorem-names.txt
awk '/^#print axioms / {print $3}' Rounding.lean | sort > axiom-names.txt
cmp theorem-names.txt axiom-names.txt
while read -r theorem; do
    grep -Fx "'Fusion.L5.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" audit.txt
done < theorem-names.txt
echo "$(wc -l < theorem-names.txt) axiom reports verified"
g++ -std=c++23 -O2 -ffp-contract=off -fno-fast-math cases.cpp -o cases
./cases > cases.out
awk '/^case path\(float\/real\)/{p=1} p{print} /^1000 exact rational arithmetic checks passed$/{exit}' RECEIPT.md > receipt-table.txt
awk '/^case path\(float\/real\)/{p=1} p{print} /^1000 exact rational arithmetic checks passed$/{exit}' cases.out > cases-table.txt
if diff -u receipt-table.txt cases-table.txt > table.diff; then
    echo 'TABLE_MATCH bit-for-bit' | tee comparison.txt
else
    echo 'ANOMALY table differs from RECEIPT.md; no tuning performed' | tee comparison.txt
    cat table.diff | tee -a comparison.txt
fi
cat cases.out
