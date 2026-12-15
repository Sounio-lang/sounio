#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-v3-sio
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --array=0-274%10
#SBATCH --cpus-per-task=20
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music-g0/v3/sio/logs/sim-%A_%a.out
#SBATCH --error=/orangefs/training/claude/tribe-music-g0/v3/sio/logs/sim-%A_%a.err
# Stage once from HEAD_C with ./bin/souc compile experiments/tribe_music_g0/g0_sim.sio -o "$BASE/g0_sim_sio"
# First submit with --array=2 --cpus-per-task=1 g0_v3.sbatch smoke
# After smoke succeeds submit g0_v3.sbatch with its default array.
set -euo pipefail
export LC_ALL=C
HEAD_C=338a0a26cb7bf5ee7ff15ff9333a76bb31eda09a
SIM_SHA=27d583a5fdefc8cff90760d7f6eb6a3579873938b065584ab321c84bc110ae4c
BASE=/orangefs/training/claude/tribe-music-g0/v3/sio
# Five contiguous 40-replicate shards per cell, ordered by (cell, first).
CELL=$((SLURM_ARRAY_TASK_ID / 5))
first=$((SLURM_ARRAY_TASK_ID % 5 * 40))
if [[ ${1:-} == smoke ]]; then CELL=$SLURM_ARRAY_TASK_ID; first=0; fi
work=$(mktemp -d /tmp/g0-v3-sio-"$SLURM_JOB_ID".XXXXXX)
trap 'rm -rf "$work"' EXIT
ulimit -s unlimited || true
cd "$work"
echo "simulator=$HEAD_C cell=$CELL first=$first"
cp "$BASE/g0_sim_sio" sim
chmod +x sim
echo "$SIM_SHA  sim" | sha256sum -c -

validate_rows() {
    awk -F '\t' -v cell="$CELL" -v rows="$2" -v first="$first" '
        NF != 83 || $1 != cell || $2 != first+NR-1 || $3 != (cell == 54 ? 200 : 100) {exit 1}
        {for (i=4; i<=83; ++i)
            if ($i !~ /^-?[0-9][.][0-9]+e[+-][0-9][0-9]$/) exit 1}
        END {if (NR != rows) exit 1}' "$1"
}

if [[ ${1:-} == smoke ]]; then
    [[ $CELL == 2 ]]
    ./sim --no-header --cell 2 --rep-start 0 --rep-end 2 > smoke_v1.tsv
    awk -F '\t' '$1 == 2 && ($2 == 0 || $2 == 1)' "$BASE/../../agy/full_sio.tsv" > reference.tsv
    [[ $(wc -l < reference.tsv) == 2 ]]
    cmp reference.tsv smoke_v1.tsv
    echo "v1 byte comparison passed"
    ./sim --no-header --v3 --cell 2 --rep-start 0 --rep-end 2 > smoke_v3.tsv
    validate_rows smoke_v3.tsv 2
    # At a_i = 0 the three individual attenuations must leave ED unchanged.
    awk -F '\t' '$77 != $81 || $77 != $82 || $77 != $83 || $77 == $79 {exit 1}' smoke_v3.tsv
    echo "v3 two finite 83-column rows and attenuation control passed"
    sha256sum reference.tsv smoke_v1.tsv smoke_v3.tsv
    cp smoke_v1.tsv smoke_v3.tsv "$BASE/"
    exit 0
fi

workers=$SLURM_CPUS_PER_TASK
pids=()
for ((i=0; i<workers; i++)); do
    ./sim --no-header --v3 --cell "$CELL" --rep-start "$((first+40*i/workers))" \
        --rep-end "$((first+40*(i+1)/workers))" > "part.$i" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
for ((i=0; i<workers; i++)); do cat "part.$i"; done > cell.tsv
validate_rows cell.tsv 40
out="$BASE/shards/$SLURM_ARRAY_JOB_ID"
mkdir -p "$out"
shard="$out/cell_${CELL}_${first}_sio.tsv"
cp cell.tsv "$shard.tmp"
mv "$shard.tmp" "$shard"
sha256sum "$shard"
