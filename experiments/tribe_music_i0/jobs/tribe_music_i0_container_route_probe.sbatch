#!/usr/bin/env bash
# I0 follow-up: report-only unprivileged container-route prerequisites.
# No package or runtime installation is attempted.
# Source branch: research/tribe-music-i0-codex; preparation parent: 4f0615f69.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-route
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:03:00
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/followups/slurm-%x-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/followups/slurm-%x-%j.err

set -u

RESULT_ROOT=/orangefs/training/claude/tribe-music/receipts/followups/container-route
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}"
mkdir -p "$RESULT_DIR"
RESULT="$RESULT_DIR/route-probe.txt"

{
  echo 'status=OBSERVED'
  echo "job_id=${SLURM_JOB_ID}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo 'operation=report-only; no installation attempted'
  if command -v unshare >/dev/null 2>&1; then
    unshare -Ur true
    echo "unshare_userns_rc=$?"
  else
    echo 'unshare=NOT_FOUND'
    echo 'unshare_userns_rc=NOT_RUN'
  fi
  if test -r /proc/sys/user/max_user_namespaces; then
    echo "max_user_namespaces=$(cat /proc/sys/user/max_user_namespaces)"
  else
    echo 'max_user_namespaces=NOT_PRESENT'
  fi
  if test -r /proc/sys/kernel/unprivileged_userns_clone; then
    echo "unprivileged_userns_clone=$(cat /proc/sys/kernel/unprivileged_userns_clone)"
  else
    echo 'unprivileged_userns_clone=NOT_PRESENT'
  fi
  for tool in fuse fusermount fusermount3 squashfuse; do
    if command -v "$tool" >/dev/null 2>&1; then
      echo "command-v-${tool}=$(command -v "$tool")"
    else
      echo "command-v-${tool}=NOT_FOUND"
    fi
  done
  if test -e /dev/fuse; then
    stat -c 'dev_fuse=present mode=%a type=%F' /dev/fuse
  else
    echo 'dev_fuse=NOT_PRESENT'
  fi
  echo '-- result of probe 36413 --'
  sacct -X -j 36413 -o 'JobID%18,JobName%40,Partition,Elapsed,State,ExitCode,NodeList' < /dev/null 2>&1
  echo "finished=$(date --iso-8601=seconds)"
} > "$RESULT"

sha256sum "$RESULT" > "$RESULT_DIR/SHA256SUMS"
printf 'OBSERVED container_route_probe=%s sha256=%s\n' "$RESULT" "$(cut -d' ' -f1 "$RESULT_DIR/SHA256SUMS")"
exit 0

# --- I0_CA_BUNDLE_FOLLOWS ---
