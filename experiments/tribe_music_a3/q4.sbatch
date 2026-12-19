#!/bin/bash
#SBATCH --job-name=sato-q4-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q4/sio/job-%j.log
# Prediction: unit job under 10 minutes and 8 GiB RSS.
# Prediction: full synthetic job under 24 hours and 32 GiB RSS.
set -euo pipefail
work=/tmp/sato-q4-sio-$SLURM_JOB_ID
out=/orangefs/training/claude/tribe-music/a3-q4/sio
mkdir "$work"
cd "$work"
git init -q
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$1"
git cat-file -e "$1^{commit}"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$1"
export SOUNIO_SOUC_ENGINE=madaros
ulimit -s unlimited
src=experiments/tribe_music_a3/q4.sio
./bin/souc check "$src"
./bin/souc build "$src" -o "$work/q4"
./q4 --unit
g++ -std=c++23 -O2 experiments/tribe_music_a3/q4_refusals.cpp -o q4_refusals
for mode in empty nr nonfinite; do
    ./q4_refusals "$work/refusal" "$mode"
    touch refusal-counts.log
    if ./q4 "$work/refusal" "$work/refusal-counts.log" > refusal.tsv 2> refusal.err; then
        echo "expected refusal for $mode"
        exit 1
    fi
    cat refusal.err
    test ! -s refusal.tsv
    case "$mode" in
        empty) grep -Fxq 'empty parcel P001' refusal.err ;;
        nr) grep -Eq 'zero NR residual variance .*hemi-L.*func.gii' refusal.err ;;
        nonfinite) grep -Eq 'refused .*hemi-L.*func.gii status=9' refusal.err ;;
    esac
done
if [[ ${2:-unit} == full ]]; then
 root=/orangefs/training/claude/tribe-music/a3-q4/synthetic
 test -f "$root/READY"
 test "${SLURM_CPUS_PER_TASK:-1}" -ge 16
 touch counts.log
 ./q4 "$root" "$work/counts.log" --workers16 > results.tsv
 test "$(head -1 results.tsv)" = $'variant\tregion\tquantity\tvalue'
 awk -f experiments/tribe_music_a3/q4_schema.awk results.tsv
 cat counts.log
 test "$(wc -l < counts.log)" -eq 60
 cp results.tsv "$out/results.$SLURM_JOB_ID.tmp"
 mv "$out/results.$SLURM_JOB_ID.tmp" "$out/results.tsv"
 sha256sum "$out/results.tsv"
fi
if [[ ${2:-unit} == fixture ]]; then
 # Prediction: 3-draw, 200-parcel independent fixture under 20 minutes and 8 GiB.
 ./q4_refusals "$work/finite" finite
 touch finite.log
 ./q4 "$work/finite" "$work/finite.log" --fixture-three-draws > finite.tsv
 awk -f experiments/tribe_music_a3/q4_schema.awk finite.tsv
 test "$(wc -l < finite.log)" -eq 60
 wc -l finite.tsv
 sha256sum finite.tsv
fi
