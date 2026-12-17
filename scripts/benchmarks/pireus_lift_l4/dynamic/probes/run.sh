#!/bin/bash
# Same seeds across every policy. Counterbalance asynchronous and graph order.
set -euo pipefail
export OMP_NUM_THREADS=20 OMP_WAIT_POLICY=passive
sha256sum host dyn.ptx oracle
./oracle
./oracle probe-tests
: >traces.gz
for n in 250 4000; do
    for noise in 0 1; do
        rev=$(( (noise + ($n==4000) + $1) % 2 ))
        echo TABLE "2 0 $n $noise"
        ./oracle "$n" 0 "$noise" 2 -1 0 0 >table
        sha256sum table
        # V3 / V4 pairs with opposite within-pair order on the reverse pass.
        list="2 4 8 16 32 1"
        if ((rev)); then list="1 32 16 8 4 2"; fi
        if [[ $1 == 3 ]]; then
            list="8 1 4 32 2 16"
            if ((rev)); then list="16 2 32 4 1 8"; fi
        fi
        for policy in $list; do
            for j in 0 1; do
                cfg=$((64*policy + 3 + (rev^j)))
                echo CASE "2 0 $n $noise $cfg 1 $rev"
                ./oracle "$n" 0 "$noise" 2 "$cfg" 1 "$rev" <table | ./host
                sha256sum score
                gzip -c score >>traces.gz
            done
        done
    done
done
echo ARCHIVE
base64 traces.gz
