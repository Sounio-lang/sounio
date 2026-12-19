#!/bin/bash
set -euo pipefail
z=$(cd "$(dirname "$0")" && pwd)
stage=$1
case "$stage" in
    dev) files="inputs expected"; sha256sum -c "$z/../data.sha256";;
    test) files="fresh policy";;
    *) exit 1;;
esac
sha256sum sweep {Max,Select,GatherMax,Probe16,Max16,Select16,GatherMax16}.cubin $files >"$stage.sha"
tar czf - sweep {Max,Select,GatherMax,Probe16,Max16,Select16,GatherMax16}.cubin $files "$stage.sha" | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:15:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c "$1.sha"
./sweep "$1"' run "$stage" | tee "$stage.log"
grep -qx PASS "$stage.log"
