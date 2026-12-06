#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-layout
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/layout-%j.log
# 5ba5dbccbf863466f07e24238a93e1840b8ec7c8. P1.1 requires preserving module-local origins of colliding declaration names.
set -euo pipefail
b=/orangefs/training/claude/p1-codex
w=/tmp/p1-layout-$SLURM_JOB_ID
out=$b/evidence/layout-$SLURM_JOB_ID
mkdir -p "$w/home" "$out"
export HOME="$w/home" XDG_CACHE_HOME="$w/home/.cache" LEAN_NUM_THREADS=1
export PATH="/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH"
cp -a "$b/evidence/$1/olean" "$w/lib"
export LEAN_PATH="$w/lib"
(cd "$w/lib" && find . -name '*.olean' | sed 's|^./||;s|/|.|g;s|\.olean$||' | LC_ALL=C sort) > "$out/modules.txt"
srun -n1 -c1 --mem=0 -J p1-layout "$b/bin/layout" "$out/modules.txt" "$out" > "$out/layout.tsv"
cat "$out"/group-*.txt | LC_ALL=C sort > "$w/assigned"
cmp "$out/modules.txt" "$w/assigned"
touch "$out/ok"
rm -rf "$w"
