#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
p=$(realpath "$x/../../../../../../../../../../../../../../../../../remote.sh")
cp "$2"/{frozen,data}.sha .
sha256sum -c counter.sha
bash "$p" mktemp -d /scratch/pireus-continuity-20260906/counter.XXXXXXXX >remote_dir
dir=$(cat remote_dir)
tar czf - base.sio gp2_counter_l4.sio counter counter.sha frozen.sha data.sha | bash "$p" tar xzf - -C "$dir"
bash "$p" bash -ec 'cd "$1"; while read -r hash name;do ln -s "$2/$name" "$name";done < <(cat frozen.sha data.sha)' stage "$dir" "$1"
slurm-live sbatch --parsable -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c2 --mem=24G -t 00:28:00 -D "$dir" -o "$dir/%j.log" -e "$dir/%j.err" "$x/job.sh" |tee jobid
