#!/bin/bash
set -euo pipefail
tar czf - trace replay manifest Fixed16.ptx Guard.ptx Stress.ptx run.sh | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c8 --mem=3G -t 00:30:00 -D /tmp bash -c '
set -eu
dir=$(mktemp -d); cd "$dir"; trap "rm -rf -- $dir" EXIT
tar xzf -
bash run.sh "$@"' run "$@"
