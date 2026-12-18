#!/bin/bash
set -euo pipefail
tar czf - panel | slurm-live srun -p cpu-hpc -w "${1:-dl380-dl380-proxmox}" -n1 -c"$3" --mem=10G -t 00:55:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d /orangefs/training/factor512.XXXXXXXX)
echo "$SLURM_JOB_ID $d"
cd "$d"; tar xzf -
export OMP_NUM_THREADS=$2 OMP_WAIT_POLICY=passive
block(){
    ./panel "$1" "$(($1+7))" 1 >events"$1" 2>states"$1"
    test "$(stat -c%s states"$1")" = "$((16192*8144))"
    sha256sum states"$1" events"$1" >ready"$1"
}
for n in $(seq "$1" 32 "$(($1+96))"); do
    pids=()
    for j in 0 8 16 24; do block "$((n+j))" & pids+=($!); done
    for pid in "${pids[@]}"; do wait "$pid"; done
    echo READY "$n"
done' prep "$2" "$(($3/4))"
