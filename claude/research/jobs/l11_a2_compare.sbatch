#!/bin/bash
# L11/A2 verdict on P2 and P4. Submit with --dependency=afterok:<l11_a2_g0 array>
#SBATCH --job-name=l11-a2-cmp
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --chdir=/orangefs/training/claude-hpc/jobs/l11-a2
#SBATCH --output=/orangefs/training/claude-hpc/jobs/l11-a2/log/compare.log
set -euo pipefail
T=/orangefs/training/claude/tribe-music-g0/v3/sio/full_sio.tsv
sha256sum "$T" bin/a2_compare
bin/a2_compare "$T" g0
