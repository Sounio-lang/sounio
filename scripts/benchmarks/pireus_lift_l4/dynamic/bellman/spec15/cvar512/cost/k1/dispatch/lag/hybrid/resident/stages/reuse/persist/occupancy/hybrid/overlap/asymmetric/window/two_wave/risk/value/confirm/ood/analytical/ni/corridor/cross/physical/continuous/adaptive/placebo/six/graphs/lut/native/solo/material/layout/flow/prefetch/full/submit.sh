#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
p=$(realpath "$x/../../../../../../../../../../../../../../../../remote.sh")
sha256sum -c frozen.sha data.sha
bash "$p" mktemp -d /scratch/pireus-continuity-20260906/full.XXXXXXXX >remote_dir
dir=$(cat remote_dir)
tar czf - $(awk '{print $2}' frozen.sha) frozen.sha data.sha | bash "$p" tar xzf - -C "$dir"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=9G -t 00:16:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
