#!/bin/bash
set -euo pipefail
tar czf - panel | slurm-live srun -p cpu-hpc -w gpuorangefs-r770-proxmox -n1 -c64 --mem=5G -t 00:25:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d /scratch/pireus-continuity-20260906/spec15.XXXXXXXX)
echo "$SLURM_JOB_ID $d"
cd "$d"; tar xzf -
export OMP_NUM_THREADS=32 OMP_WAIT_POLICY=passive
block(){
    ./panel "$1" "$(($1+7))" 1 >events"$1" 2>states"$1"
    test "$(stat -c%s states"$1")" = "$((16192*8144))"
    sha256sum states"$1" events"$1" >ready"$1"
}
for n in 188 204 220 236; do
    block "$n" & pid=$!
    block "$((n+8))"
    wait "$pid"
    echo READY "$n"
done'
