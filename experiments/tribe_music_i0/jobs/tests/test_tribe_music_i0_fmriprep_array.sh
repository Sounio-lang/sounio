#!/usr/bin/env bash
set -euo pipefail

job="$(cd "$(dirname "$0")/.." && pwd)/tribe_music_i0_fmriprep_array.sbatch"

require_text() {
  local text="$1"
  grep -Fq -- "$text" "$job" || { echo "FAIL: missing in job file: $text" >&2; exit 1; }
}

require_text '# Prediction I-P5: 0.5-1.5 h per run'
require_text '#SBATCH --array=0-4%5'
require_text 'FS_RUN="$RESULT_DIR/freesurfer-subjects"'
require_text 'cp -a "$IMAGE/opt/freesurfer/subjects/fsaverage5" "$FS_RUN/"'
require_text '--bind "$BIDS:/data:ro,$FREESURFER:/fs-source:ro,$FS_RUN:/fs,'
require_text 'sha256sum -c SHA256SUMS'
require_text 'source_sha256_before.txt'
require_text 'source_sha256_after.txt'
require_text 'local runs=(01 02 03 04 05 06)'
require_text '_hemi-L_space-fsaverage5_bold.func.gii'
require_text '_hemi-R_space-fsaverage5_bold.func.gii'
require_text '_desc-confounds_timeseries.tsv'
require_text '_desc-preproc_bold.json'
require_text '_task-Test_run-01_bold.json'

if grep -Fq 'WORK="/tmp' "$job"; then
  echo 'fMRIPrep work/log path must not be node-private /tmp' >&2
  exit 1
fi
if grep -Fq '$FREESURFER:/fs:ro' "$job"; then
  echo 'downloaded FreeSurfer tree must not be the writable /fs bind' >&2
  exit 1
fi

echo 'PASS: fMRIPrep array has writable FreeSurfer staging, source checksums, and strict output checks'
