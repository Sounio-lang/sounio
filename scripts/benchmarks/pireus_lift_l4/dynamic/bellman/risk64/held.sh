#!/bin/bash
set -euo pipefail
export OMP_WAIT_POLICY=passive
: >all.csv
prepare_block(){
    OMP_NUM_THREADS=24 ./panel "$1" "$(($1+7))" 1 >"events$1" 2>"states$1"
    test "$(stat -c%s "states$1")" = "$((16192*8144))"
}
prepare_block 124
for start in {124..180..8}; do
    echo BATCH "$start"
    if ((start<180)); then prepare_block "$((start+8))" & pid=$!; fi
    sha256sum "states$start" "events$start"
    wc -l "events$start"
    cat "events$start" >>all.csv
    for arm in fixed 8RB Late15 Risk {10..16}; do
        id=0
        case $arm in
            fixed) probe=67; file=fixed;;
            8RB) probe=80; file=8RB; id=1;;
            Late15) probe=80; file=Late15; id=2;;
            Risk) probe=80; file=Risk; id=3;;
            *) probe=$((63+arm)); file=counterfactual;;
        esac
        echo CASE "$arm"
        cp "$file.ptx" dyn.ptx
        sha256sum dyn.ptx
        OMP_NUM_THREADS=8 ./matched "$id" "$probe" "$start" <"states$start" | ./fork
        sha256sum scores
        cat scores >>all.csv
    done
    rm "states$start"
    if ((start<180)); then wait "$pid"; fi
done
echo ARCHIVE
gzip -c all.csv |base64
