#!/bin/bash
set -euo pipefail
tar czf - panel | slurm-live srun -p cpu-hpc -w "$1" -n1 -c32 --mem=4G -t 00:30:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
echo "$SLURM_JOB_ID $d" >&2
cd "$d"; tar xzf -
export OMP_NUM_THREADS=32
if [ "$1" = test ]; then
    ./panel 52 59 1 >test.csv 2>states
    test "$(stat -c%s states)" = "$((16192*8144))"
    sha256sum states test.csv
else
    ./panel "$2" "$3" 0
    if [ "$2" = 8 ]; then ./panel 24 27 0; fi
    rm panel; rmdir "$d"
fi' run "${@:2}"
