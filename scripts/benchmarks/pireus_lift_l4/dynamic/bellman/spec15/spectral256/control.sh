#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
python3 "$p/control.py" "$1"
tar czf - trace *.input Fixed16.ptx Spec.ptx Guard.ptx | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=1G -t 00:03:00 -D /tmp bash -c '
set -eu
dir=$(mktemp -d); cd "$dir"; trap "rm -rf -- $dir" EXIT
tar xzf -
echo JOB=$SLURM_JOB_ID
sha256sum trace *.ptx
for arm in Fixed16 Spec Guard; do
    echo "$arm"
    cp "$arm.ptx" dyn.ptx
    ./trace <"$arm.input"
done'
