#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=passive
sha256sum host oracle *.ptx
./oracle
./oracle probe-tests
if [[ $1 == timing ]]; then
    : >all.csv
    cp dyn.ptx reference
    for n in 250 4000; do for noise in 0 1; do
        ./oracle "$n" 0 "$noise" 16 -1 0 0 >table
        echo TABLE "16 $n $noise"
        sha256sum table
        kernels=(reference gram.ptx wait.ptx)
        ids=(67 71 80)
        for rep in 0 1 2; do for j in 0 1 2; do
            k=$(((rep+j+noise)%3))
            cp "${kernels[k]}" dyn.ptx
            echo CASE "$rep ${ids[k]}"
            sha256sum dyn.ptx
            ./oracle "$n" 0 "$noise" 16 "$((64*ids[k]+4))" 1 "$(((rep+noise)%2))" <table | ./host
            sha256sum score
            cat score >>all.csv
        done; done
    done; done
    echo ARCHIVE
    gzip -c all.csv |base64
    exit 0
fi
: >all.csv
for panel in "$@"; do
    for n in 250 4000; do
        for noise in 0 1; do
            if [[ $panel == 0 && $n$noise != 2500 ]]; then continue; fi
            echo TABLE "$panel $n $noise"
            ./oracle "$n" 0 "$noise" "$panel" -1 0 0 >table
            sha256sum table
            ./oracle "$n" 0 "$noise" "$panel" 4292 0 3 <table | ./host
            sha256sum events
            cat events >>all.csv
        done
    done
done
echo ARCHIVE
gzip -c all.csv |base64
