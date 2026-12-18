#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=passive
cache=$1
out=$cache/run-$SLURM_JOB_ID
mkdir "$out"
exec > >(tee "$out/held.log") 2>&1
echo JOB="$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c manifest
cat manifest
: >"$out/held.csv"
for start in {252..500..8}; do
    if ((start>=380)); then cache=$2; fi
    echo BATCH "$start"
    until [[ -s "$cache/ready$start" ]] && [[ $(wc -l <"$cache/ready$start") = 2 ]]; do sleep 2; done
    (cd "$cache"; sha256sum --quiet -c ready"$start"; cat ready"$start")
    wc -l <"$cache/events$start"
    cat "$cache/events$start" >>"$out/held.csv"
    for name in Fixed16 Spec Guard; do
        id=0; probe=80
        if [[ $name = Fixed16 ]]; then probe=67; fi
        if [[ $name = Spec ]]; then id=1; fi
        if [[ $name = Guard ]]; then id=2; fi
        echo CASE "$name"
        cp "$name.ptx" dyn.ptx
        sha256sum dyn.ptx
        ./matched "$id" "$probe" "$start" <"$cache/states$start" | ./trace
        sha256sum scores
        cat scores >>"$out/held.csv"
    done
done
cd "$out"
gzip -6 -c held.csv >held.gz
sha256sum held.csv held.gz
echo COMPLETE
