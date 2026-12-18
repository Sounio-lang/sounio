#!/usr/bin/env bash
# Slurm validation for the N-26 formal model.
# The source snapshot and outputs live on the training filesystem only.
#SBATCH --job-name=n26-lean
#SBATCH --output=/orangefs/training/claude/n26-lean/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/n26-lean/slurm-%j.err
#SBATCH --qos=normal
#SBATCH --partition=gpu-orangefs,cpu-hpc
#SBATCH --exclude=gpuorangefs-multi-spark-8e54,gpuorangefs-multi-spark-3c59,dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

ROOT=/orangefs/training/claude/n26-lean/src
LEAN_ROOT=/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux
OUT=/orangefs/training/claude/n26-lean
export HOME="$OUT/home"
export XDG_CACHE_HOME="$HOME/.cache"
export TMPDIR="$OUT/tmp"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"

export PATH="$LEAN_ROOT/bin:$PATH"
export BUILD_JOB_ID="${SLURM_JOB_ID:-unknown}"

cd "$ROOT/formal"
lake build N26FactorModel
cd "$ROOT"
bash scripts/ci/lean_axiom_report.sh > "$OUT/n26-axiom-report-${BUILD_JOB_ID}.txt"
grep -E 'N26|depends on axioms' "$OUT/n26-axiom-report-${BUILD_JOB_ID}.txt" > "$OUT/n26-axiom-summary-${BUILD_JOB_ID}.txt"
if grep -q 'sorryAx' "$OUT/n26-axiom-report-${BUILD_JOB_ID}.txt"; then
  echo 'unexpected sorryAx in N-26 report' >&2
  exit 1
fi

exit 0
