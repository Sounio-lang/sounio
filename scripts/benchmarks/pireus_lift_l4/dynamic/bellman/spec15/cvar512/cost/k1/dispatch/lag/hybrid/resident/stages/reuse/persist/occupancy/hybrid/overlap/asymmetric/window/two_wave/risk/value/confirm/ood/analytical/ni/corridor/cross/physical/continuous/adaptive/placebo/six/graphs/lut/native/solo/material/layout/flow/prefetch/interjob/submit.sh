#!/bin/bash
# Reuse a staged 51082 build on the GPU node. Run from empty scratch.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
bridge=$1
remote=$2
receipt=$3
test ! -e jobs
cat "$receipt"/{inputs,flow}.sha >expected
bash "$bridge" bash -ec 'cd "$1"; cat inputs.sha flow.sha; sha256sum -c inputs.sha flow.sha >&2' verify "$remote" >actual
cmp expected actual
for i in {1..5}; do
    slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox \
        --gres=gpu:l4:1 -n1 -c2 --mem=4G -t 00:15:00 -D "$remote" \
        -o "$remote/%j.log" -e "$remote/%j.err" "$x/../job.sh" | tee -a jobs
done
