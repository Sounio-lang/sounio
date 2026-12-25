#!/bin/bash
# From the mirror scratch root, with remote.sh and a frozen W0 job directory.
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
ref=$root/$(dirname "$(git -C "$root" ls-files 'docs/*full/w0/rates.csv')")
c=$3
mkdir "$c"
cd "$c"
cp "$ref"/frozen.sha "$ref/$c"/{data.sha,panel.sha} .
gzip -dc "$ref/$c/groups.gz" | ../build/history >shadow 2>stats
sha256sum shadow >shadow.sha
dir=$(bash "$1" mktemp -d /scratch/pireus-continuity-20260906/mirror.XXXXXXXX)
echo "$dir" >remote_dir
tar czf - frozen.sha panel.sha data.sha shadow.sha -C ../build history mirror policy.cubin mirror.sha |
    bash "$1" bash -c 'set -e; cd "$1"; tar xzf -; for name in $(awk "{print \$2}" frozen.sha data.sha panel.sha); do ln -s "$2/$name" "$name"; done' stage "$dir" "$2"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=12G -t 00:32:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
