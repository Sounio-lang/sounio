#!/bin/bash
#SBATCH --job-name=l5-round
#SBATCH --partition=cpu-hpc,gpu-orangefs
#SBATCH --qos=selfcompile
#SBATCH --exclude=gpuorangefs-multi-spark-3c59,gpuorangefs-multi-spark-8e54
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
sha256sum Rounding.lean cases.py
test "$(git -C .lake/packages/mathlib rev-parse HEAD)" = db584cd6d46c92f209a44c0f1c829460d327499d
lean --version | grep -F "version 4.33.0,"
lake env lean -DwarningAsError=true Rounding.lean | tee audit.txt
python3 - <<'PY'
import re
from pathlib import Path

source = Path('Rounding.lean').read_text()
names = re.findall(r'^theorem (\S+)', source, re.M)
assert names and len(set(names)) == len(names)
assert sorted(names) == sorted(re.findall(r'^#print axioms (\S+)', source, re.M))
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
lines = Path('audit.txt').read_text().splitlines()
assert sorted(lines) == sorted(
    f"'Fusion.L5.{n}' depends on axioms: [propext, Classical.choice, Quot.sound]" for n in names
), lines
print(len(names), 'axiom reports verified')
PY
python3 cases.py
