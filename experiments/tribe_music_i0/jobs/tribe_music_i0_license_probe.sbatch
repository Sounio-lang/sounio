#!/usr/bin/env bash
# I0 follow-up: verify that the Slurm job user can read the founder-provided
# FreeSurfer license. Never print or copy its contents.
# Source branch: research/tribe-music-i0-codex; preparation parent: 4f0615f69.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-license
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/followups/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/followups/slurm-%x-%j.err

set -euo pipefail

RESULT_ROOT=/orangefs/training/claude/tribe-music/receipts/followups/license
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}"
mkdir -p "$RESULT_DIR"
RESULT="$RESULT_DIR/license-probe.txt"
LICENSE=/orangefs/training/claude/tribe-music/restricted/freesurfer/license.txt

{
  echo 'status=OBSERVED'
  echo "job_id=${SLURM_JOB_ID}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo 'prediction=job user can read founder-provided license.txt'
  if test -r "$LICENSE"; then
    echo 'readable=yes'
    stat -c 'mode=%a size=%s' "$LICENSE"
    prefix=$(sha256sum "$LICENSE" | cut -c1-16)
    echo "sha256_prefix=${prefix}"
  else
    echo 'readable=no'
    echo 'sha256_prefix=NOT_COMPUTED'
    exit 1
  fi
  echo "finished=$(date --iso-8601=seconds)"
} > "$RESULT"

sha256sum "$RESULT" > "$RESULT_DIR/SHA256SUMS"
printf 'OBSERVED license_probe=%s sha256=%s\n' "$RESULT" "$(cut -d' ' -f1 "$RESULT_DIR/SHA256SUMS")"
exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
