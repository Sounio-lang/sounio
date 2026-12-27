#!/bin/bash
#SBATCH --job-name=sato-q1-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/sio/job-%j.log
# Runs q1.sio on the synthetic tree. Observed (Slurm 42297): 20 min, 7.2 GB.
# Usage: sbatch q1.sbatch <commit> <synthetic root>
set -euo pipefail
commit=${1:?supply exact commit}
input_root=${2:?supply synthetic root}
test -d "$input_root"
work=/tmp/sato-q1-sio-$SLURM_JOB_ID
mkdir "$work"
cd "$work"
git init -q
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$commit"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$commit"
export SOUNIO_SOUC_ENGINE=madaros
ulimit -s unlimited
./bin/souc --version
./bin/souc build experiments/tribe_music_a3/q1.sio -o "$work/q1"
dest=/orangefs/training/claude/tribe-music/a3-q1/sio/results.tsv
touch "$work/counts.log"
if ! "$work/q1" "$input_root" "$work/counts.log" > "$work/results.tsv"; then
    cat "$work/counts.log"
    tail -20 "$work/results.tsv"
    exit 1
fi
cat "$work/counts.log"
test "$(wc -l < "$work/counts.log")" -eq 60
test "$(head -1 "$work/results.tsv")" = $'subject\tregion\tquantity\tvalue'
cp "$work/results.tsv" "$dest.$SLURM_JOB_ID.tmp"
mv "$dest.$SLURM_JOB_ID.tmp" "$dest"
sha256sum "$dest"
