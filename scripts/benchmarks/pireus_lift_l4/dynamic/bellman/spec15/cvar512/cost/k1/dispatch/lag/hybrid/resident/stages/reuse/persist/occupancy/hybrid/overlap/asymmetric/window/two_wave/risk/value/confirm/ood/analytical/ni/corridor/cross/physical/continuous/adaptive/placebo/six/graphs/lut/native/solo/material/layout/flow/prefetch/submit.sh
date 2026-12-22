#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
sha256sum -c inputs.sha flow.sha
bash "$x/../../../../../../../../../../../../../../../remote.sh" mktemp -d /scratch/pireus-continuity-20260906/prefetch.XXXXXXXX >remote_dir
dir=$(cat remote_dir)
tar czf - $(awk '{print $2}' inputs.sha flow.sha) inputs.sha flow.sha | bash "$x/../../../../../../../../../../../../../../../remote.sh" tar xzf - -C "$dir"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=4G -t 00:15:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
