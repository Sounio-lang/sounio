#!/usr/bin/env bash
# I0 station: Sato (external inputs)
# I0 worktree commit at preparation time: 54747adcc
# I0-P1 prediction: 30 test BOLD files are 513884512 bytes each; test events are identical across subjects; 60 distinct test clips; no train/test overlap.
# I0-P3 prediction: cpu-hpc nodes have no container runtime.
# This job is deliberately small and records only runtime facts.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-runtime-cpu
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/var/lib/cephfs-slurm/training/claude/tribe-music/receipts/slurm-%x-%j.out
#SBATCH --error=/var/lib/cephfs-slurm/training/claude/tribe-music/receipts/slurm-%x-%j.err

set -euo pipefail

RESULT_ROOT=/var/lib/cephfs-slurm/training/claude/tribe-music/receipts/runtime
RESULT_DIR="$RESULT_ROOT/cpu-${SLURM_JOB_ID}"
mkdir -p "$RESULT_DIR"
RESULT="$RESULT_DIR/runtime.txt"

{
  echo "status=OBSERVED"
  echo "job_id=${SLURM_JOB_ID}"
  echo "job_name=${SLURM_JOB_NAME}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "started=$(date --iso-8601=seconds)"
  echo "commit=54747adcc"
  echo "prediction.I0-P3=cpu-hpc nodes have no container runtime"
  echo
  for tool in apptainer singularity docker podman; do
    if command -v "$tool" >/dev/null 2>&1; then
      printf 'command-v-%s=%s\n' "$tool" "$(command -v "$tool")"
    else
      printf 'command-v-%s=NOT_FOUND\n' "$tool"
    fi
  done
  echo "kernel=$(uname -srvmo)"
  echo "glibc=$(getconf GNU_LIBC_VERSION 2>&1 || true)"
  echo "ldd=$(ldd --version 2>&1 | head -n 1 || true)"
  echo "tmp=$(df -Pk /tmp)"
  echo "tmp-stat=$(stat -f -c 'blocks=%b free=%a available_bytes=%f' /tmp 2>&1 || true)"
  echo "finished=$(date --iso-8601=seconds)"
} > "$RESULT"

sha256sum "$RESULT" > "$RESULT_DIR/SHA256SUMS"
printf 'OBSERVED runtime_probe=%s sha256=%s\n' "$RESULT" "$(cut -d' ' -f1 "$RESULT_DIR/SHA256SUMS")"

exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
