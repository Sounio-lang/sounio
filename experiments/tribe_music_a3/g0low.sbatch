#!/bin/bash
#SBATCH --job-name=sato-g0low-sio
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --chdir=/tmp
#SBATCH --time=12:00:00
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-g0low/sio/job-%j.log
# Amendment 1: 480 replicates at 5 CPU minutes each = 40 CPU hours, ideal 2.5 h.
# Based on measured 16-worker pilot and the first-replicate barrier, predict
# 5.5 h simulation plus 30 min VC and setup; under 8 h and 16 GiB batch RSS.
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
[[ $2 == full ]]
mkdir rows
run_rows() {
    xargs -n2 -P "$SLURM_CPUS_PER_TASK" bash -ec '
        file=$(printf "rows/%02d-%03d" "$1" "$2")
        ./g0low sim "$1" "$2" > "$file" || exit 255
    ' _
}
publish_rows() {
    local n=$1 name=$2
    {
        printf 'cell\trep'
        for region in ALL AUD; do
            for e in E0 ET EL ED N1 N2 N3 N4 N5 TX TXI; do printf '\t%s.%s' "$region" "$e"; done
        done
        printf '\tALL.iself\tALL.iothers\tAUD.iself\tAUD.iothers\tJ1\tJ2\tJ3\tJ4\tJ5\tK1\tK2\tK3\tK4\n'
        cat rows/*
    } > merged
    awk -F '\t' -v n="$n" 'NF!=37 {exit 1} NR>1 && ($1!=int((NR-2)/n) || $2!=(NR-2)%n) {exit 1} NR>1 {for(i=3;i<=NF;i++) if($i!~/^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ && !(i>=29 && $i=="NA")) exit 1} END {if(NR!=24*n+1)exit 1}' merged
    if [[ $n == 2 ]]; then
        cut -f1-33 merged > old-columns
        cmp old-columns "$out/pilot-43373.tsv"
    fi
    cp merged "$out/$name.$SLURM_JOB_ID.tmp"
    mv "$out/$name.$SLURM_JOB_ID.tmp" "$out/$name.tsv"
    sha256sum "$out/$name.tsv"
}
# Hard barrier: all 24 replicate-zero rows finish before any replicate-one task.
for r in 0 1; do
    for ((c=0;c<24;++c)); do echo "$c $r"; done | run_rows
    if [[ $r == 0 ]]; then publish_rows 1 rep0; else publish_rows 2 pilot; fi
done
./bin/souc check experiments/tribe_music_a3/q4.sio
./bin/souc build experiments/tribe_music_a3/q4.sio -o "$work/q4"
export G0S_CXX_TAR="$out/fixture-compiler.tar"
bash experiments/tribe_music_a3/q4_refusals.sh
./g0low vc /orangefs/training/claude/tribe-music/a3-q4/synthetic "$work/vc.tsv"
test "$(wc -l < vc.tsv)" -eq 25
head -21 vc.tsv | cmp - "$out/vc-synthetic-43373.tsv"
cp vc.tsv "$out/vc-synthetic.$SLURM_JOB_ID.tmp"
mv "$out/vc-synthetic.$SLURM_JOB_ID.tmp" "$out/vc-synthetic.tsv"
for ((r=2;r<20;++r)); do for ((c=0;c<24;++c)); do echo "$c $r"; done; done | run_rows
publish_rows 20 results
