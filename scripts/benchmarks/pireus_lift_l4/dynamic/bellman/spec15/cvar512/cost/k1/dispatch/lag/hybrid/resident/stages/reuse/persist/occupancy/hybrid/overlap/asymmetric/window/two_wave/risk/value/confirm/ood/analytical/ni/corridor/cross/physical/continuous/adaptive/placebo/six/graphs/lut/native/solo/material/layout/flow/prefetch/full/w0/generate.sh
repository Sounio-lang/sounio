#!/bin/bash
set -euo pipefail
cp "$1"/{generator,offset}.cpp .
sed -i 's/7471104+983040/7471104+1024000+4096*cohort/;1i static int cohort;' offset.cpp
sed -i 's/argc==2/argc==3/;s/int start=atoi(argv\[1\]);/int start=atoi(argv[1]); cohort=atoi(argv[2]);/;s/events(4\*1012)/events(32*1012)/' generator.cpp
g++ -O3 -static -fopenmp -I. generator.cpp -o generate
block(){
    set -eo pipefail
    local part="$1/part$2"
    if [[ -s "$part" ]]; then return; fi
    for attempt in {1..4}; do
        if tar czf - generate | slurm-live srun -p cpu-hpc -n1 -c32 --mem=2G -t 00:12:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo "$1 $2 $SLURM_JOB_ID" >&2
OMP_NUM_THREADS=32 ./generate "$2" "$1"' gen "$1" "$2" >"$part.tmp"; then
            mv "$part.tmp" "$part"
            return
        fi
    done
    exit 1
}
export -f block
mkdir -p {0..4}
for i in {0..4}; do
    for s in $(seq 1160 32 1448); do echo "$i $s"; done
done | xargs -P4 -n2 bash -ec 'block "$1" "$2"' gen
