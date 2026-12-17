#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=passive
sha256sum host oracle *.ptx
./oracle
./oracle probe-tests
: >all.csv
for panel in "$@"; do
    for n in 250 4000; do
        for noise in 0 1; do
            if [[ $panel == 0 && $n$noise != 2500 ]]; then continue; fi
            echo TABLE "$panel $n $noise"
            ./oracle "$n" 0 "$noise" "$panel" -1 0 0 >table
            sha256sum table
            ./oracle "$n" 0 "$noise" "$panel" 4292 0 2 <table | ./host
            sha256sum events
            cat events >>all.csv
        done
    done
done
echo ARCHIVE
gzip -c all.csv |base64
