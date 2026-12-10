#!/usr/bin/env bash
# I0 item 7: fMRIPrep 23.2.0 on the 30 Test runs, one subject per array task.
# Preparation parent: 9089102ae; setup job must establish the private sandbox first.
# Prediction I-P5: 0.5–1.5 h per run.
# The downloaded recon-all trees are read-only inputs of record; each task gets a
# writable per-subject copy plus fsaverage5 from the image's FreeSurfer subjects.
# Submit with: cat this-file /etc/ssl/certs/ca-certificates.crt | sbatch -

#SBATCH --job-name=tribe-i0-fmriprep
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --array=0-4%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=24000M
#SBATCH --time=02:00:00
# Keep the active dl380 lane untouched; the array is allowed on the other cpu-hpc nodes.
#SBATCH --exclude=dl380-dl380-proxmox,dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --output=/orangefs/training/claude/tribe-music/receipts/fmriprep/slurm-%A_%a.out
#SBATCH --error=/orangefs/training/claude/tribe-music/receipts/fmriprep/slurm-%A_%a.err

set -u -o pipefail

BASE=/orangefs/training/claude/tribe-music
BIDS="$BASE/data/ds003720"
FREESURFER="$BASE/data/freesurfer"
LICENSE_DIR="$BASE/restricted/freesurfer"
IMAGE="$BASE/images/fmriprep-23.2.0"
TOOLS="$BASE/tools/apptainer"
APP="$TOOLS/usr/bin/apptainer"
LIBSUBID_DIR="$TOOLS/deps/libsubid4/usr/lib/x86_64-linux-gnu"
OUT="$BASE/derivatives/fmriprep"
TEMPLATEFLOW="$BASE/tools/templateflow"
RESULT_ROOT="$BASE/receipts/fmriprep/runs"
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
FS_RUN="$RESULT_DIR/freesurfer-subjects"
WORK="$RESULT_DIR/work"

subjects=(001 002 003 004 005)
SUBJECT="${subjects[$SLURM_ARRAY_TASK_ID]}"

mkdir -p "$OUT" "$TEMPLATEFLOW" "$RESULT_DIR" "$FS_RUN" "$WORK"
test -x "$APP"
test -d "$IMAGE"
test -d "$IMAGE/opt/freesurfer/subjects/fsaverage5"
test -d "$BIDS/sub-$SUBJECT"
test -d "$FREESURFER/sub-$SUBJECT"
test -r "$LICENSE_DIR/license.txt"

set +e
(
  cd "$FREESURFER" && sha256sum -c SHA256SUMS
) > "$RESULT_DIR/source_sha256_before.txt" 2>&1
source_before_rc=$?
set -e
test "$source_before_rc" -eq 0

test ! -e "$FS_RUN/sub-$SUBJECT"
test ! -e "$FS_RUN/fsaverage5"
cp -a "$FREESURFER/sub-$SUBJECT" "$FS_RUN/"
cp -a "$IMAGE/opt/freesurfer/subjects/fsaverage5" "$FS_RUN/"
test -d "$FS_RUN/sub-$SUBJECT"
test -w "$FS_RUN"
test -w "$FS_RUN/fsaverage5"

export APPTAINER_CONFDIR="$TOOLS/etc/apptainer"
export APPTAINER_CACHEDIR="$TOOLS/cache"
export APPTAINER_LOCALCACHEDIR="$RESULT_DIR/apptainer-cache"
export APPTAINER_TMPDIR="$RESULT_DIR/apptainer-tmp"
export LD_LIBRARY_PATH="$LIBSUBID_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$APPTAINER_LOCALCACHEDIR" "$APPTAINER_TMPDIR"

status=FAILED
run_rc=99
started=$(date --iso-8601=seconds)

set +e
"$APP" exec --userns \
  --bind "$BIDS:/data:ro,$FREESURFER:/fs-source:ro,$FS_RUN:/fs,$LICENSE_DIR:/fs-license:ro,$OUT:/out,$WORK:/work,$TEMPLATEFLOW:/templateflow" \
  --env TEMPLATEFLOW_HOME=/templateflow \
  "$IMAGE" fmriprep /data /out participant \
  --participant-label "$SUBJECT" \
  --task-id Test \
  --fs-subjects-dir /fs \
  --output-spaces fsaverage5 MNI152NLin2009cAsym:res-2 \
  --use-syn-sdc \
  --skip-bids-validation \
  --fs-license-file /fs-license/license.txt \
  --nthreads 8 \
  --omp-nthreads 4 \
  --mem-mb 24000 \
  --work-dir /work \
  > "$RESULT_DIR/fmriprep.log" 2>&1
run_rc=$?
set -e

check_subject_outputs() {
  local check_rc=0
  local expected=0
  local found=0
  local run stem path json
  local runs=(01 02 03 04 05 06)

  for run in "${runs[@]}"; do
    stem="$OUT/sub-$SUBJECT/func/sub-${SUBJECT}_task-Test_run-${run}"
    for path in \
      "${stem}_space-fsaverage5_hemi-L_bold.func.gii" \
      "${stem}_space-fsaverage5_hemi-R_bold.func.gii" \
      "${stem}_desc-confounds_timeseries.tsv" \
      "${stem}_desc-preproc_bold.json"; do
      expected=$((expected + 1))
      if [[ -s "$path" ]]; then
        echo "output=FOUND path=$path"
        found=$((found + 1))
      else
        echo "output=MISSING path=$path"
        check_rc=1
      fi
    done

    json="${stem}_desc-preproc_bold.json"
    if [[ -s "$json" ]]; then
      if python3 - "$json" <<'PY'
import json
import pathlib
import sys

json.load(pathlib.Path(sys.argv[1]).open())
PY
      then
        echo "json=VALID path=$json"
      else
        echo "json=INVALID path=$json"
        check_rc=1
      fi
    fi
  done

  echo "required_output_files=$found/$expected"
  [[ "$found" -eq 24 ]] || check_rc=1
  return "$check_rc"
}

set +e
(
  cd "$FREESURFER" && sha256sum -c SHA256SUMS
) > "$RESULT_DIR/source_sha256_after.txt" 2>&1
source_after_rc=$?
check_subject_outputs > "$RESULT_DIR/output_check.txt" 2>&1
check_rc=$?
set -e

status=FAILED
final_rc=1
if [[ "$run_rc" -eq 0 && "$source_before_rc" -eq 0 && "$source_after_rc" -eq 0 && "$check_rc" -eq 0 ]]; then
  status=ESTABLISHED
  final_rc=0
fi

{
  echo "status=$status"
  echo "job_id=${SLURM_JOB_ID}"
  echo "array_task_id=${SLURM_ARRAY_TASK_ID}"
  echo "subject=sub-${SUBJECT}"
  echo "node=${SLURMD_NODENAME:-unknown}"
  echo "partition=${SLURM_JOB_PARTITION}"
  echo "qos=${SLURM_JOB_QOS:-unknown}"
  echo "started=$started"
  echo "finished=$(date --iso-8601=seconds)"
  echo 'command_flags=--task-id Test --use-syn-sdc --skip-bids-validation --output-spaces fsaverage5 MNI152NLin2009cAsym:res-2 --nthreads 8 --omp-nthreads 4 --mem-mb 24000'
  echo "fmriprep_returncode=$run_rc"
  echo "work_dir=$WORK"
  echo "output_dir=$OUT/sub-$SUBJECT"
  echo "source_subjects_dir=$FREESURFER"
  echo "writable_subjects_dir=$FS_RUN"
  echo "source_sha256_manifest=$FREESURFER/SHA256SUMS"
  echo "source_sha256_before_rc=$source_before_rc"
  echo "source_sha256_after_rc=$source_after_rc"
  echo "output_check_rc=$check_rc"
  echo 'required_output_check_begin'
  cat "$RESULT_DIR/output_check.txt"
  echo 'required_output_check_end'
  echo 'slice_timing_references_begin'
  find "$BIDS/sub-$SUBJECT/func" -maxdepth 1 -type f -name '*_task-Test_run-*_bold.json' -print | sort \
    | while IFS= read -r json; do
        python3 - "$json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
doc = json.loads(path.read_text())
timing = doc.get("SliceTiming")
if timing is None:
    print(f"{path}\tSliceTiming=ABSENT")
else:
    print(f"{path}\tSliceTiming={json.dumps(timing, separators=(',', ':'))}")
PY
      done
  echo 'slice_timing_references_end'
  echo 'confound_files_begin'
  find "$OUT/sub-$SUBJECT" -type f -name '*desc-confounds_timeseries.tsv' -print 2>/dev/null | sort || true
  echo 'confound_files_end'
  echo "final_returncode=$final_rc"
} | tee "$RESULT_DIR/receipt.txt"

find "$RESULT_DIR" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum > "$RESULT_DIR/SHA256SUMS"
printf 'fmriprep subject=%s status=%s receipt=%s sha256=%s\n' \
  "$SUBJECT" "$status" "$RESULT_DIR/receipt.txt" "$(sha256sum "$RESULT_DIR/receipt.txt" | cut -d' ' -f1)"
exit "$final_rc"

# --- I0_CA_BUNDLE_FOLLOWS ---
