#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
bridge=$2
cd "$1"
test ! -e jobid
sha256sum -c data.sha panel.sha
bash "$bridge" mktemp -d /scratch/pireus-continuity-20260906/reuseI.XXXXXXXX >remote_dir
dir=$(cat remote_dir)
tar czf - fresh cohort size panel.sha data.sha -C ../build reuse.sha $(awk '{print $2}' ../build/reuse.sha) frozen.sha $(awk '{print $2}' ../build/frozen.sha) | bash "$bridge" tar xzf - -C "$dir"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=16G -t 00:25:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
