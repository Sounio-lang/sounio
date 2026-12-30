#!/bin/bash
# [L11/B7] Verdict aggregation after the parity array
# (submit with --dependency=afterany:<array job id>).
# Requires SOUNIO_SHA, same pin as the array.
#SBATCH --job-name=l11-b7-score
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/l11-b7/logs/score-%j.log
set -euo pipefail
test -n "${SOUNIO_SHA:-}"
BASE=/orangefs/training/claude/tribe-music
B7=$BASE/l11-b7
W=/tmp/l11-b7-score-$SLURM_JOB_ID
mkdir -p "$W/home"; trap 'rm -rf "$W"' EXIT; export HOME=$W/home
echo "node $(hostname) score sha $SOUNIO_SHA start $(date -Is)"
git init -q "$W/r"; cd "$W/r"
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$SOUNIO_SHA"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SOUNIO_SHA"
export SOUNIO_SOUC_ENGINE=madaros
export SOUNIO_STDLIB_PATH="$W/r/stdlib"
ulimit -s unlimited
./bin/souc build experiments/l11_b7/parity_score.sio -o "$W/parity_score" > "$W/build.log" 2>&1 || { tail -40 "$W/build.log"; exit 1; }
"$W/parity_score" "$B7/native" "$B7/metrics" "$B7/prep" "$B7/verdict.f64"
echo "score done $(date -Is)"
