#!/bin/bash
# L11/A2, P3 P5 P6 P7: calibration against known truth.
# Submit with: sbatch --array=0-3 l11_a2_calibration.sbatch   (binary in $JOB/bin/a2_cal)
#SBATCH --job-name=l11-a2-cal
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --chdir=/orangefs/training/claude-hpc/jobs/l11-a2
#SBATCH --output=/orangefs/training/claude-hpc/jobs/l11-a2/log/cal-%a.log
set -euo pipefail
B=/orangefs/training/claude-hpc/jobs/l11-a2/bin/a2_cal
sha256sum "$B"
case $SLURM_ARRAY_TASK_ID in
  0) "$B" se 2000 ;;
  1) "$B" perm 20000 ;;
  2) "$B" ceiling 4000 ;;
  3) "$B" boot 300 ;;
esac
echo "seconds=$SECONDS"
