#!/bin/bash
#SBATCH --job-name=sato-q1-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/sio/job-%j.log
# Witness prediction: less than 5 minutes, peak RSS below 4 GiB.
# Full synthetic AUD prediction: positive r and positive r_spec for a planted
# clip-specific response. The ingestion witness does not estimate either.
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
test -d "$input_root"
export SOUNIO_SOUC_ENGINE=madaros
ulimit -s unlimited
./bin/souc --version
./bin/souc build experiments/tribe_music_a3/q1.sio -o "$work/witness"
python3 - <<'PY'
import base64, struct, zlib
from pathlib import Path
for i, samples in enumerate([(3., 1.), (float('nan'), 1.), (float('nan'), float('inf'))]):
    payload = base64.b64encode(zlib.compress(struct.pack('<ff', *samples))).decode()
    Path(f'case{i}.gii').write_text('<GIFTI NumberOfDataArrays="1"><DataArray Intent="NIFTI_INTENT_TIME_SERIES" DataType="NIFTI_TYPE_FLOAT32" Encoding="GZipBase64Binary" Endian="LittleEndian" Dimensionality="1" Dim0="2"><Data>'+payload+'</Data></DataArray></GIFTI>')
PY
for i in 0 1 2; do
    echo "known_nonfinite=$i"
    "$work/witness" "case$i.gii"
done
