#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
(cd "$x";sha256sum -c -) <protocol.sha
sha256sum -c tested.sha
bash "$x/../../../../../../../../../../remote.sh" mktemp -d /scratch/pireus-continuity-20260906/native.XXXXXXXX >remote_dir
dir=$(cat remote_dir)
tar czf - $(awk '{print $2}' tested.sha) tested.sha | bash "$x/../../../../../../../../../../remote.sh" tar xzf - -C "$dir"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=5G -t 00:22:00 -D "$dir" -o "$dir/job.log" -e "$dir/job.err" "$x/job.sh" |tee jobid
