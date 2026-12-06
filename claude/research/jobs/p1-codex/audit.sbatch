#!/usr/bin/env bash
#SBATCH --job-name=p1-codex-audit
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/tmp
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/p1-codex/evidence/audit-%j.log
# 5ba5dbccbf863466f07e24238a93e1840b8ec7c8. P1.1 presupposes complete export coverage.
set -euo pipefail
b=/orangefs/training/claude/p1-codex
w=/tmp/p1-audit-$SLURM_JOB_ID
src=$b/evidence/export-$2
mkdir -p "$w/home"
export HOME="$w/home" XDG_CACHE_HOME="$w/home/.cache" LEAN_NUM_THREADS=1
export PATH="/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux/bin:$PATH"
cp -a "$b/evidence/$1/olean" "$w/lib"
export LEAN_PATH="$w/lib"
cd "$w"
rc=0
srun -n1 -c1 --mem=0 -J p1-audit "$b/bin/audit-modules" "$src/modules.txt" "$src/inventory.jsonl" > "$b/evidence/audit-$SLURM_JOB_ID.tsv" || rc=$?
rm -rf "$w"
exit "$rc"
