#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
sha256sum -c freeze.sha
sha256sum -c ni.sha
(cd "$x"; sha256sum -c -) < protocol.sha
bash "$x/../remote.sh" mktemp -d /scratch/pireus-continuity-20260906/union-ni.XXXXXXXX >remote_dir
p=$(cat remote_dir)
sha256sum -c tested.sha
tar czf - $(awk '{print $2}' tested.sha) tested.sha | bash "$x/../remote.sh" tar xzf - -C "$p"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 02:30:00 -D "$p" -o "$p/ni.log" -e "$p/ni.err" --wrap='set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cp $(awk "{print \$2}" tested.sha) tested.sha "$d"
cd "$d"
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c tested.sha
./ni'|tee jobid
