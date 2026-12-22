#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
sha256sum -c data.sha elf.sha
bash "$x/../../../../../../../../../../../remote.sh" mktemp -d /scratch/pireus-continuity-20260906/solo.XXXXXXXX >remote_dir
dir=$(cat remote_dir)
tar czf - $(awk '{print $2}' data.sha elf.sha) data.sha elf.sha | bash "$x/../../../../../../../../../../../remote.sh" tar xzf - -C "$dir"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=4G -t 00:22:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
