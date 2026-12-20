#!/bin/bash
#SBATCH --job-name=sato-g0low-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --chdir=/tmp
#SBATCH --time=83:00:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-g0low/sio/job-%j.log
# Initial predictions: pilot < 90 min, 16 GiB. Full < 5 days, 16 GiB.
# Pilot-based full prediction: 3218 minutes, under 4827 minutes and 16 GiB RSS on 16 CPUs.
set -euo pipefail
work=/tmp/g0low-sio-$SLURM_JOB_ID
out=/orangefs/training/claude/tribe-music/a3-g0low/sio
mkdir "$work"
export work
cd "$work"
git init -q
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$1"
git cat-file -e "$1^{commit}"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$1"
export SOUNIO_SOUC_ENGINE=madaros
ulimit -s unlimited
src=experiments/tribe_music_a3/g0low.sio
./bin/souc check "$src"
./bin/souc build "$src" -o "$work/g0low"
./g0low --unit
[[ ${2:-unit} == unit ]] && exit 0
if [[ $2 == pilot ]]; then
    ./bin/souc check experiments/tribe_music_a3/q4.sio
    ./bin/souc build experiments/tribe_music_a3/q4.sio -o "$work/q4"
    export G0S_CXX_TAR="$out/fixture-compiler.tar"
    bash experiments/tribe_music_a3/q4_refusals.sh
    ./g0low vc /orangefs/training/claude/tribe-music/a3-q4/synthetic "$work/vc.tsv"
    test "$(wc -l < vc.tsv)" -eq 21
    cp vc.tsv "$out/vc-synthetic.tmp"
    mv "$out/vc-synthetic.tmp" "$out/vc-synthetic.tsv"
    reps=2
elif [[ $2 == full ]]; then
    reps=200
else exit 2
fi
mkdir rows
export work
for ((c=0;c<24;++c)); do for ((r=0;r<reps;++r)); do echo "$c $r"; done; done |
 xargs -n2 -P "$SLURM_CPUS_PER_TASK" bash -ec './g0low sim "$1" "$2" > "$(printf "rows/%02d-%03d" "$1" "$2")"' _
{
 printf 'cell\trep'
 for region in ALL AUD; do for e in E0 ET EL ED N1 N2 N3 N4 N5 TX TXI; do printf '\t%s.%s' "$region" "$e"; done; done
 printf '\tALL.iself\tALL.iothers\tAUD.iself\tAUD.iothers\tJ1\tJ2\tJ3\tJ4\tJ5\n'
 cat rows/*
} > merged
awk -F '\t' -v n="$reps" 'NF!=33 {exit 1} NR>1 && ($1!=int((NR-2)/n) || $2!=(NR-2)%n) {exit 1} NR>1 {for(i=3;i<=NF;i++) if($i!~/^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ && !(i>=29 && $i=="NA")) exit 1} END {if(NR!=24*n+1)exit 1}' merged
if [[ $2 == full ]]; then
    awk -F "\t" 'NR==1 || $2<2' merged > repeated.tsv
    cmp "$out/pilot.tsv" repeated.tsv
fi
name=results
[[ $2 == pilot ]] && name=pilot
cp merged "$out/$name.tmp"
mv "$out/$name.tmp" "$out/$name.tsv"
sha256sum "$out/$name.tsv"
