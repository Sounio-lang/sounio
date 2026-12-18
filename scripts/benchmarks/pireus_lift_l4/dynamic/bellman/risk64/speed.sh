#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=passive
: >all.csv
arms=(fixed 8RB Late15 Risk)
panels=(124 145 166 187)
for r in 0 1 2 3; do
    p=${panels[r]}
    for n in 250 4000; do for noise in 0 1; do
        ./oracle "$n" 0 "$noise" "$p" -1 0 0 >table
        echo TABLE "$p" "$n" "$noise"
        sha256sum table
        for j in 0 1 2 3; do
            arm=${arms[(r+j+noise)%4]}
            id=0
            case $arm in
                fixed) probe=67;;
                8RB) probe=80; id=1;;
                Late15) probe=80; id=2;;
                Risk) probe=80; id=3;;
            esac
            echo CASE "$arm"
            cp "$arm.ptx" dyn.ptx
            sha256sum dyn.ptx
            MODEL=$id ./oracle "$n" 0 "$noise" "$p" "$((64*probe+4))" 1 "$(((r+noise)%2))" <table | ./host
            sha256sum score
            cat score >>all.csv
        done
    done; done
done
echo ARCHIVE
gzip -c all.csv |base64
