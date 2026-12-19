#!/bin/bash
set -euo pipefail
z=$(cd "$(dirname "$0")" && pwd)
sed -n '/^sed -e/,/spec.cpp >stream.cpp/p' "$z/../../../../../../../../fixtures.sh" | bash -e
g++ -O3 -static -fopenmp -I. "$z/../../../../../../fresh.cpp" -o generate
part(){
    tar czf - generate | slurm-live srun -p cpu-hpc -w "$1" -n1 -c48 --mem=2G -t 00:15:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo "$1 $SLURM_JOB_ID" >&2
OMP_NUM_THREADS=48 ./generate "$1"' gen "$2" >"part$2"
}
part dl380-dl380-proxmox 1810 & a=$!
part dl380p-dl380p-proxmox 1814 & b=$!
part dl380-dl380-proxmox 1818 & c=$!
part gpuorangefs-multi-r740-proxmox 1822 & d=$!
for id in "$a" "$b" "$c" "$d"; do wait "$id";done
cat part{1810,1814,1818,1822} >holdout
