#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=passive
out=$1/run-$SLURM_JOB_ID
mkdir "$out"
echo JOB="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,driver_version --format=csv
sha256sum -c manifest
cat manifest
cp "$1"/{events.csv,records,inputs.sha256} .
sha256sum -c inputs.sha256
cat inputs.sha256
wc -l events.csv
cp events.csv "$out/held.csv"
launch(){
    echo CASE "$1" "$2" "$3"
    cp "$1.ptx" dyn.ptx
    sha256sum dyn.ptx
    ./replay "$2" "$3" | ./trace
    sha256sum scores
    cat scores >>"$out/held.csv"
}
launch Fixed16 0 0
launch Guard 1 0
for h in 8 16; do
    for k in 1 2 4 8 16; do launch Stress "$h" "$k"; done
done
cd "$out"
gzip -6 -c held.csv >held.gz
sha256sum held.csv held.gz
echo COMPLETE
