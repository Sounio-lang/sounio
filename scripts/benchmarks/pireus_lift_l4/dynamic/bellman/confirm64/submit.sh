#!/bin/bash
set -euo pipefail
name=$1
shift
tar czf - host oracle *.ptx models.json special.cpp fork matched panel src | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c32 --mem=4G -t 00:30:00 -D /tmp /bin/bash -c '
set -eu
dir=$(mktemp -d); cd "$dir"; trap "rm -rf -- $dir" EXIT
echo JOB=$SLURM_JOB_ID
tar xzf -
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c src/frozen.sha256; cat src/frozen.sha256; bash src/"$1".sh "$@"
' run "$name" "$@" |tee "$name.raw" |awk '/^ARCHIVE/{archive=1} !archive && /JOB|NVIDIA|TABLE|DIFF|FAIL|GROUP|DYNAMIC_PASS|BATCH|MATCH_PASS/{print;fflush()}'
sed '/^ARCHIVE/,$d' "$name.raw" >"$name.log"
sed '1,/^ARCHIVE$/d' "$name.raw" |base64 -d |gzip -dc >"$name.csv"
