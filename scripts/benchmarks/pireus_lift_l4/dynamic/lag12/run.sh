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
        echo TABLE "6 0 $n $noise"
        ./oracle "$n" 0 "$noise" 6 -1 0 0 >table
        sha256sum table
        # V3 / V4 pairs with opposite within-pair order on the reverse pass.
        list="67 68 69 70"
        if ((rev)); then list="70 69 68 67"; fi
        if [[ $1 == 3 ]]; then
            list="69 67 70 68"
            if ((rev)); then list="68 70 67 69"; fi
        fi
        kernels=(veto progressive late bridge)
        for policy in $list; do
            cp "${kernels[policy-67]}.ptx" dyn.ptx
            sha256sum dyn.ptx
            for j in 0 1; do
                cfg=$((64*policy + 3 + (rev^j)))
                echo CASE "6 0 $n $noise $cfg 1 $rev"
                ./oracle "$n" 0 "$noise" 6 "$cfg" 1 "$rev" <table | ./host
                sha256sum score
                gzip -c score >>traces.gz
            done
        done
    done
done
echo ARCHIVE
base64 traces.gz
