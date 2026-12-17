#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=passive
sha256sum host oracle *.ptx
./oracle probe-tests
mapfile -t rows <arms
: >all.csv
for n in 250 4000; do for noise in 0 1; do
    ./oracle "$n" 0 "$noise" 52 -1 0 0 >table
    echo TABLE 52 "$n" "$noise"
    sha256sum table
    for j in {0..18}; do
        k=$(((j*7+n)%19))
        if ((noise)); then k=$((18-k)); fi
        read -r arm id probe <<<"${rows[k]}"
        echo CASE "$arm"
        cp "$arm.ptx" dyn.ptx
        sha256sum dyn.ptx
        MODEL=$id ./oracle "$n" 0 "$noise" 52 "$((64*probe+4))" 1 "$((j%2))" <table | ./host
        sha256sum score
        cat score >>all.csv
    done
done; done
echo ARCHIVE
gzip -c all.csv |base64
