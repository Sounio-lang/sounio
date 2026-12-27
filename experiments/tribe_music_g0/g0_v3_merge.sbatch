#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-v3-sio-merge
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music-g0/v3/sio/logs/merge-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music-g0/v3/sio/logs/merge-%j.err
# sbatch --dependency=afterok:"$array" g0_v3_merge.sbatch "$array"
# Stage from HEAD_C with ./bin/souc compile experiments/tribe_music_g0/g0_analyze_v3.sio -o "$BASE/g0_analyze_v3_sio"
set -euo pipefail
export LC_ALL=C
HEAD_C=932c3fa79e317e792fb5e15f511419ca332ef46b
ANA_SHA=f910792a14e029e9f657bd043da33e2625b59c2d847683245334b75bd78c8972
BASE=/orangefs/training/claude/tribe-music-g0/v3/sio
array=${1:?missing array job ID}
[[ $array =~ ^[0-9]+$ ]]
echo "analyzer=$HEAD_C array=$array"
work=$(mktemp -d /tmp/g0-merge-sio-"$SLURM_JOB_ID".XXXXXX)
trap 'rm -rf "$work"' EXIT
ulimit -s unlimited || true
cd "$work"

# Require every shard, in numeric order. Recheck the entire key sequence
# to catch any repeats, gaps, transpositions or accidental headers.
for ((cell=0; cell<55; cell++)); do
    for first in 0 40 80 120 160; do
        cat "$BASE/shards/$array/cell_${cell}_${first}_sio.tsv"
    done
done > full_sio.tsv
awk -F '\t' '
    NF != 83 || $1 != int((NR-1)/200) || $2 != (NR-1)%200 || $3 != ($1==54 ? 200 : 100) {exit 1}
    {for (i=4; i<=83; ++i)
        if ($i !~ /^-?[0-9][.][0-9]+e[+-][0-9][0-9]$/) exit 1}
    END {if (NR != 11000) exit 1}' full_sio.tsv
sha256sum full_sio.tsv > SHA256SUMS
for file in full_sio.tsv SHA256SUMS; do
    cp "$file" "$BASE/$file.$SLURM_JOB_ID.tmp"
    mv "$BASE/$file.$SLURM_JOB_ID.tmp" "$BASE/$file"
done
(cd "$BASE" && sha256sum -c SHA256SUMS)

# Exercise the analyzer on the merged Sounio data only. Keep predictions
# private to this temporary directory and require the full output structure.
cp "$BASE/g0_analyze_v3_sio" analyzer
chmod +x analyzer
echo "$ANA_SHA  analyzer" | sha256sum -c -
./analyzer --sio full_sio.tsv --cpp full_sio.tsv > self.txt
awk -F '\t' '
    /^AGREEMENT/ && $2=="n_compared=11000" && $3=="missing_rows=0" && $NF=="verdict=PASS" {a++}
    /^V3_CELL/ {n++}
    /^V3_P[123]/ {p++}
    /^HABITUATION_TRIGGER/ {h++}
    /^GATE_V3/ {g++}
    END {if (a!=1 || n!=55 || p!=3 || h!=1 || g!=1) exit 1}' self.txt
echo "Sounio-only analyzer self-test completed"
