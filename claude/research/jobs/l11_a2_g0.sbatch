#!/bin/bash
# L11/A2, P2 and P4: the G0 v3 generator through stdlib fmri::fingerprint, one cell per task.
# Submit with: sbatch --array=0-54%10 l11_a2_g0.sbatch   (binary in $JOB/bin/g0_a2)
#SBATCH --job-name=l11-a2-g0
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --nice=100
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --chdir=/orangefs/training/claude-hpc/jobs/l11-a2
#SBATCH --output=/orangefs/training/claude-hpc/jobs/l11-a2/log/g0-%a.log
set -euo pipefail
JOB=/orangefs/training/claude-hpc/jobs/l11-a2
W=$(mktemp -d /tmp/l11a2.XXXX); trap 'rm -rf "$W"' EXIT
export W CELL=$SLURM_ARRAY_TASK_ID
cp "$JOB/bin/g0_a2" "$W/sim"; sha256sum "$W/sim"
seq 0 199 | xargs -P "$SLURM_CPUS_PER_TASK" -I{} sh -c '"$W/sim" --a2 --cell "$CELL" --rep-start {} --rep-end $(({} + 1)) > "$W/{}.tsv"'
cat "$W"/*.tsv | sort -n -k2,2 > "$W/all"
[ "$(wc -l < "$W/all")" = 200 ]
cp "$W/all" "$JOB/g0/cell-$CELL.tsv"
echo "DONE cell=$CELL seconds=$SECONDS"
