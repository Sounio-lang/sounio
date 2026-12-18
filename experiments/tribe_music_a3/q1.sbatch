#!/bin/bash
#SBATCH --job-name=sato-q1-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/sio/job-%j.log
# Prediction before submission: small finite fixture <15 min and <6 GiB;
# all-parcel 101-vertex fixture <30 minutes and <6 GiB;
# coordinator synthetic tree, if full size, <12 hours and <40 GiB.
# A planted clip-specific AUD signal will yield positive r and r_spec and
# true r above the run-shift control. Fixture targets r and r_spec >0.98.
set -euo pipefail
commit=${1:?supply exact lane commit}
input_root=${2:?supply synthetic root}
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
src=experiments/tribe_music_a3
./bin/souc build "$src/q1.sio" -o "$work/q1"
out=/orangefs/training/claude/tribe-music/a3-q1/sio
if [[ "$input_root" == fixture || "$input_root" == complete ]]; then
    fixture_mode="$input_root"
    input_root="$work/fixture"
    python3 "$src/test_fixture.py" "$input_root" "$fixture_mode"
    last="$input_root/derivatives/fmriprep-25.2.8/sub-005/func/sub-005_task-Test_run-06_hemi-R_space-fsaverage5_bold.func.gii"
    dest="$out/fixture-$SLURM_JOB_ID.tsv"
else
    test -d "$input_root"
    dest="$out/results.tsv"
fi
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
if [[ -n "${last:-}" ]]; then
    python3 "$src/check_fixture.py" "$dest" "$fixture_mode"
    if [[ "$fixture_mode" == complete ]]; then exit 0; fi
    cp tests/fixtures/fmri/surface/bad_nan.func.gii "$last"
    if "$work/q1" "$input_root" > refusal.log; then exit 1; fi
    cat refusal.log
    grep -F "$last status=9" refusal.log
    ! grep -q $'\t' refusal.log
fi
