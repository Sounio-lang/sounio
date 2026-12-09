#!/usr/bin/env bash
# I0 item 7: fMRIPrep 23.2.0 on the 30 Test runs, one subject per array task.
# Preparation parent: 9089102ae; setup job must establish the private sandbox first.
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
LIBSUBID_ROOT="$TOOLS/deps/libsubid5"
OUT="$BASE/derivatives/fmriprep"
TEMPLATEFLOW="$BASE/tools/templateflow"
RESULT_ROOT="$BASE/receipts/fmriprep/runs"
RESULT_DIR="$RESULT_ROOT/job-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
WORK="/tmp/tribe-fmriprep-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"

subjects=(001 002 003 004 005)
SUBJECT="${subjects[$SLURM_ARRAY_TASK_ID]}"

mkdir -p "$OUT" "$TEMPLATEFLOW" "$RESULT_DIR" "$WORK"
test -x "$APP"
test -d "$IMAGE"
test -d "$BIDS/sub-$SUBJECT"
test -d "$FREESURFER/sub-$SUBJECT"
test -r "$LICENSE_DIR/license.txt"

export APPTAINER_CONFDIR="$TOOLS/etc/apptainer"
export APPTAINER_CACHEDIR="$TOOLS/cache"
export APPTAINER_LOCALCACHEDIR="$WORK/apptainer-cache"
export APPTAINER_TMPDIR="$WORK/apptainer-tmp"
export LD_LIBRARY_PATH="$LIBSUBID_ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$APPTAINER_LOCALCACHEDIR" "$APPTAINER_TMPDIR"

status=FAILED
run_rc=99
started=$(date --iso-8601=seconds)

set +e
"$APP" exec --userns --cleanenv \
  --env "LD_LIBRARY_PATH=$LIBSUBID_ROOT/usr/lib/x86_64-linux-gnu" \
  --bind "$BIDS:/data:ro,$FREESURFER:/fs:ro,$LICENSE_DIR:/fs-license:ro,$OUT:/out,$WORK:/work,$TEMPLATEFLOW:/templateflow" \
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

if [[ "$run_rc" -eq 0 ]]; then
  status=ESTABLISHED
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
  echo 'slice_timing_references_begin'
  find "$BIDS/sub-$SUBJECT/func" -maxdepth 1 -type f -name '*_task-Test_bold.json' -print | sort \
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
    print(f"{path}\tSliceTiming_count={len(timing)}\tSliceTiming_first={timing[0]}\tSliceTiming_last={timing[-1]}")
PY
      done
  echo 'slice_timing_references_end'
  echo 'confound_files_begin'
  find "$OUT/sub-$SUBJECT" -type f -name '*desc-confounds_timeseries.tsv' -print 2>/dev/null | sort || true
  echo 'confound_files_end'
} | tee "$RESULT_DIR/receipt.txt"

find "$RESULT_DIR" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum > "$RESULT_DIR/SHA256SUMS"
printf 'fmriprep subject=%s status=%s receipt=%s sha256=%s\n' \
  "$SUBJECT" "$status" "$RESULT_DIR/receipt.txt" "$(sha256sum "$RESULT_DIR/receipt.txt" | cut -d' ' -f1)"
exit "$run_rc"

# --- I0_CA_BUNDLE_FOLLOWS ---
