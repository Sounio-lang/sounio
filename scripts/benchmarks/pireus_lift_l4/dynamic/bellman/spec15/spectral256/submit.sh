#!/bin/bash
set -euo pipefail
tar czf - trace matched manifest Fixed16.ptx Guard.ptx Spec.ptx run.sh | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c16 --mem=3G -t 00:18:00 -D /tmp bash -c '
set -eu
dir=$(mktemp -d); cd "$dir"; trap "rm -rf -- $dir" EXIT
tar xzf -
bash run.sh "$1" "$2"' run "$1" "$2"
