#!/bin/bash
# From the waves scratch root, with remote.sh and a frozen W0 job directory.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$root/$(dirname "$(git -C "$root" ls-files 'docs/*full/w0/rates.csv')")
c=$3
mkdir "$c"
cd "$c"
cp "$ref"/frozen.sha "$ref/$c"/{data.sha,panel.sha} .
dir=$(bash "$1" mktemp -d /scratch/pireus-continuity-20260906/waves.XXXXXXXX)
echo "$dir" >remote_dir
tar czf - frozen.sha panel.sha data.sha -C ../clean waves {Fast,Initial,Merged}{16,250}.cubin Tail{232,464,580,672,696}_{16,250}.cubin waves.sha |
    bash "$1" bash -c 'set -e; cd "$1"; tar xzf -; for name in $(awk "{print \$2}" frozen.sha data.sha panel.sha); do ln -s "$2/$name" "$name"; done' stage "$dir" "$2"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=12G -t 00:32:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
