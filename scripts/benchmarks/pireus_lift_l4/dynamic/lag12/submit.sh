#!/bin/bash
set -euo pipefail
name=$1
tar czf - host dyn.ptx veto.ptx progressive.ptx late.ptx bridge.ptx oracle run.sh controls.sh | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c24 --mem=4G -t 00:08:00 -D /tmp /bin/bash -c '
set -eu
dir=$(mktemp -d); cd "$dir"; trap "rm -rf -- $dir" EXIT
echo JOB=$SLURM_JOB_ID
tar xzf -
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
if [[ $1 = controls ]]; then bash controls.sh; else bash run.sh "$1"; fi
' run "$name" |tee "$name.raw" |awk '/^ARCHIVE/{exit_seen=1} !exit_seen && /JOB|NVIDIA|TABLE|DIFF|FAIL|GROUP|CONTROLS_PASS/{print;fflush()}'
sed '/^ARCHIVE/,$d' "$name.raw" >"$name.log"
if [[ $name != controls ]]; then
    sed '1,/^ARCHIVE$/d' "$name.raw" |base64 -d |gzip -dc >"$name.csv"
fi
