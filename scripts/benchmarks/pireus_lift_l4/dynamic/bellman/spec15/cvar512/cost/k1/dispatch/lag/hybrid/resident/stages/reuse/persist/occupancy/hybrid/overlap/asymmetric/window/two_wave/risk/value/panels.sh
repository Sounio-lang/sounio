#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c frozen.sha
sha256sum -c value.sha
(cd "$p"; sha256sum -c -) <protocol.sha
for i in 1920 1924 1928 1932; do
    tar czf - generateNew | slurm-live srun -p cpu-hpc -n1 -c32 --mem=2G -t 00:10:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo "$1 $SLURM_JOB_ID" >&2
OMP_NUM_THREADS=32 ./generateNew "$1"' gen "$i" >"part$i"
done
cat part{1920,1924,1928,1932} >valuepanel
