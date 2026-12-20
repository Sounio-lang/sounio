#!/bin/bash
# L11/A1 on ds003720: tasks 0-59 one func.gii each (grid from 0 s and from 15 s), task 60 every .annot.
# Submit with: sbatch --array=0-60%16 --export=NONE l11_a1_surface.sbatch   (binaries in $JOB/bin)
#SBATCH --job-name=l11-a1-surface
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:30:00
#SBATCH --chdir=/orangefs/training/claude-hpc/jobs/l11-a1
#SBATCH --output=/orangefs/training/claude-hpc/jobs/l11-a1/out/%a.log
set -uo pipefail
JOB=/orangefs/training/claude-hpc/jobs/l11-a1
IN=/orangefs/training/claude/tribe-music
W=$(mktemp -d /tmp/l11a1.XXXX); trap 'rm -rf "$W"' EXIT
rc=0
if [ "$SLURM_ARRAY_TASK_ID" -lt 60 ]; then
  i=$SLURM_ARRAY_TASK_ID; sub=$((i / 12 + 1)); run=$(((i % 12) / 2 + 1)); hemi=$([ $((i % 2)) = 0 ] && echo L || echo R)
  f=$IN/derivatives/fmriprep-25.2.8/sub-00$sub/func/sub-00${sub}_task-Test_run-0${run}_hemi-${hemi}_space-fsaverage5_bold
  for first in 0 15; do
    echo "FILE sub-00$sub run-0$run hemi-$hemi first=$first host=$(hostname)"
    t=$SECONDS; "$JOB/bin/a1_sio" "$f.func.gii" "$f.json" $first "$W/o.f64" > "$W/o.log"; r=$?; cat "$W/o.log"; echo "SIO rc=$r seconds=$((SECONDS - t))"
    "$JOB/bin/twin" func "$f.func.gii" "$f.json" $first "$W/o.f64" "$W/o.log" 2>&1 || rc=1
    [ $r = 0 ] || rc=1
  done
else
  for a in "$IN"/data/freesurfer/sub-00?/label/*.annot; do
    echo "FILE ${a#"$IN"/data/freesurfer/}"
    "$JOB/bin/a1_sio" annot "$a" "$W/l.f64" > "$W/l.log"; r=$?; tr '\n' ' ' < "$W/l.log"; echo
    [ $r = 0 ] || { echo "SIO rc=$r"; rc=1; continue; }
    "$JOB/bin/twin" annot "$a" "$W/l.f64" "$W/l.log" 2>&1 || rc=1
  done
fi
echo "TASK_RC=$rc"; exit $rc
