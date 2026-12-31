#!/bin/bash
# [L11/B7] Native-chain parity run, one array task per (subject, run).
# Pre-registration: experiments/l11_b7/PREREG.md (as amended).
# Requires SOUNIO_SHA in the environment: the exact commit whose
# native_chain and parity_run are built and run. The submission
# receipt records it.
#SBATCH --job-name=l11-b7-parity
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --array=0-29
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/l11-b7/logs/array-%A-%a.log
set -euo pipefail
test -n "${SOUNIO_SHA:-}"
BASE=/orangefs/training/claude/tribe-music
B7=$BASE/l11-b7
mkdir -p "$B7/native" "$B7/metrics" "$B7/logs"
S=$((SLURM_ARRAY_TASK_ID / 6 + 1))
R=$((SLURM_ARRAY_TASK_ID % 6 + 1))
SUB=$(printf 'sub-%03d' "$S")
RUN=$(printf 'run-%02d' "$R")
TAG="${SUB}_${RUN}"
W=/tmp/l11-b7-$SLURM_ARRAY_JOB_ID-$SLURM_ARRAY_TASK_ID
mkdir -p "$W/home"; trap 'rm -rf "$W"' EXIT; export HOME=$W/home
echo "node $(hostname) task $SLURM_ARRAY_TASK_ID $TAG sha $SOUNIO_SHA start $(date -Is)"
git init -q "$W/r"; cd "$W/r"
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$SOUNIO_SHA"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SOUNIO_SHA"
export SOUNIO_SOUC_ENGINE=madaros
export SOUNIO_STDLIB_PATH="$W/r/stdlib"
ulimit -s unlimited
./bin/souc --version
./bin/souc build experiments/l11_b7/native_chain.sio -o "$W/native_chain" > "$W/build1.log" 2>&1 || { tail -40 "$W/build1.log"; exit 1; }
./bin/souc build experiments/l11_b7/parity_run.sio -o "$W/parity_run" > "$W/build2.log" 2>&1 || { tail -40 "$W/build2.log"; exit 1; }
mkdir -p "$W/out"
"$W/native_chain" \
  "$BASE/data/ds003720/$SUB/func/${SUB}_task-Test_${RUN}_bold.nii" \
  "$BASE/data/ds003720/$SUB/func/${SUB}_task-Test_${RUN}_bold.json" \
  "$BASE/data/freesurfer/$SUB/surf" \
  "$B7" \
  "$W/out/$TAG" \
  "$B7/prep/${TAG}_xfm_ras.f64" header sdc
"$W/parity_run" \
  "$W/out/${TAG}_lh.f64" "$W/out/${TAG}_rh.f64" \
  "$BASE/derivatives/fmriprep-25.2.8/$SUB/func/${SUB}_task-Test_${RUN}_hemi-L_space-fsaverage5_bold.func.gii" \
  "$BASE/derivatives/fmriprep-25.2.8/$SUB/func/${SUB}_task-Test_${RUN}_hemi-R_space-fsaverage5_bold.func.gii" \
  "$BASE/data/schaefer2018-200-fsaverage5/lh.Schaefer2018_200Parcels_7Networks_order.annot" \
  "$BASE/data/schaefer2018-200-fsaverage5/rh.Schaefer2018_200Parcels_7Networks_order.annot" \
  "$W/out/$TAG"
cp "$W/out/${TAG}_lh.f64" "$W/out/${TAG}_rh.f64" "$W/out/${TAG}_meta.f64" "$B7/native/"
cp "$W/out/${TAG}_tsnr.f64" "$W/out/${TAG}_fc.f64" "$W/out/${TAG}_parc.f64" "$W/out/${TAG}_scalars.f64" "$B7/metrics/"
echo "task $TAG done $(date -Is)"
