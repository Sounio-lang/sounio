#!/bin/bash
# Run in the build directory.
set -euo pipefail
for arm in Fixed16 Spec; do ./replay prefix "$arm" >/dev/null; done
cat Fixed16.bin Spec.bin | ./score >alerts.csv
for arm in Fixed16 Spec Rollback; do ./replay real "$arm" >/dev/null; done
sha256sum trace score replay {Fixed16,Spec,Rollback}.ptx alerts.csv prefix{Fixed16,Spec}.csv real{Fixed16,Spec,Rollback}.csv >manifest
tar czf - trace score replay {Fixed16,Spec,Rollback}.ptx manifest | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=3G -t 00:05:00 -D /tmp bash -c '
set -euo pipefail
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version --format=csv
launch(){
    echo "$1 $2"
    cp "$2.ptx" dyn.ptx
    ./replay "$1" "$2" | ./trace
}
for arm in Fixed16 Spec; do launch prefix "$arm"; done
cat Fixed16.bin Spec.bin | ./score >alerts.csv
cat alerts.csv
for arm in Fixed16 Spec Rollback; do launch real "$arm"; done
sha256sum -c manifest
cat manifest' | tee l4.log
