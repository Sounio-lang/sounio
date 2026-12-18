#!/bin/bash
# Run from the diagnostic build directory.
set -euo pipefail
flag=$(./replay | ./guard)
for arm in Fixed16 Spec Guard; do ./replay "$arm" "$flag" >/dev/null; done
sha256sum replay guard trace *.diag.ptx Fixed16.csv Spec.csv Guard.csv > manifest
tar czf - replay guard trace *.diag.ptx manifest | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=3G -t 00:05:00 -D /tmp bash -c '
set -euo pipefail
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"
echo JOB=$SLURM_JOB_ID
tar xzf -
nvidia-smi --query-gpu=name,driver_version --format=csv
flag=$(./replay | ./guard)
echo VETO=$flag
test "$flag" = 1
for arm in Fixed16 Spec Guard;do
    echo "$arm"
    cp "$arm.diag.ptx" dyn.ptx
    ./replay "$arm" "$flag" | ./trace
done
sha256sum -c manifest
cat manifest' | tee l4.log
