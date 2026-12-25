#!/bin/bash
#SBATCH --job-name=sato-q5-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q5/sio/job-%j.log
# Prediction: build and unit checks under 5 minutes and 6 GiB;
# full synthetic or coordinator run under 4 hours and 16 GiB.
set -euo pipefail
base=/orangefs/training/claude/tribe-music
out=$base/a3-q5/sio
work=/tmp/sato-q5-sio-$SLURM_JOB_ID
mkdir "$work"
cd "$work"
git init -q
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$1"
git cat-file -e "$1^{commit}"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$1"
export SOUNIO_SOUC_ENGINE=madaros
ulimit -s unlimited
dir=experiments/tribe_music_a3
./bin/souc check "$dir/q5.sio"
./bin/souc build "$dir/q5.sio" -o "$work/q5"
awk 'BEGIN{for(i=0;i<615;i++)print (i==200?1:0)}' > impulse.txt
./q5 --unit impulse.txt
rc=0
./q5 --collinear 2>refusal.log || rc=$?
test "$rc" = 1
grep -Fx 'refused x_d' refusal.log
echo "unit checks complete $(date -Is)"
root=${2:-$base/a3-q5/synthetic}
touch counts.log
./q5 "$root" "$work/counts.log" > results.tsv
test "$(wc -l < counts.log)" = 60
if [[ "$root" == "$base/a3-q5/synthetic" ]]; then
    ./q5 --overlap "$base/a3-q4/sio/results.tsv" results.tsv
    awk -f "$dir/q5_validate.awk" "$base/a3-q4/sio/results.tsv" results.tsv
    target="$out/results.tsv"
else
    test "$(wc -l < results.tsv)" = 2616
    target="$out/real-$SLURM_JOB_ID.tsv"
fi
cp results.tsv "$target.$SLURM_JOB_ID.tmp"
mv "$target.$SLURM_JOB_ID.tmp" "$target"
sha256sum "$target"
