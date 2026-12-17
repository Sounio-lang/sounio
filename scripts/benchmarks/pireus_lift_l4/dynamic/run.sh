#!/bin/bash
# Run in a fresh scratch directory containing host, oracle and dyn.ptx.
set -euo pipefail
export OMP_NUM_THREADS=20 OMP_WAIT_POLICY=passive
trap 'rm -f table score traces.gz' EXIT
: >traces.gz
sha256sum dyn.ptx host oracle
./oracle
case "$1" in
  dev) panel=0; scenes="0"; modes="32 33 34 35 36 0 1 2 3 4 5";;
  time*) panel=1; scenes=0; modes="0 1 2 3 4 5";;
  stress) panel=1; scenes="1 2 3 4"; modes="0 1 2 3 4 5 19 20";;
  twins) panel=1; scenes="9 10 11"; modes="0 1 2 3 4";;
  checks) panel=1; scenes="5 6 7 8"; modes="3 4";;
  extra) panel=1; scenes=0; modes="11 12 19 20";;
  *) exit 1;;
esac
for scene in $scenes; do
for n in 250 4000; do
for noise in 0 1; do
    echo TABLE "$panel $scene $n $noise"
    ./oracle "$n" "$scene" "$noise" "$panel" -1 0 0 >table
    sha256sum table
    for rev in 0 1; do
        timed=0
        list=$modes
        if [[ $1 = time* ]]; then
            timed=1
            if ((rev)); then list="5 4 3 2 1 0"; fi
        elif ((rev)); then break; fi
        # Diagnostics only. Two untimed arms may share the uploaded fixture
        # file, but never a host process, VRAM state or score file.
        if [[ $1 == stress || $1 == twins || $1 == checks || $1 == extra ]]; then
            pids=()
            for mode in $list; do
                mkdir -p "validate-$mode"
                (
                    cd "validate-$mode"
                    ln -sf ../dyn.ptx dyn.ptx
                    echo CASE "$panel $scene $n $noise $mode $timed $rev"
                    OMP_NUM_THREADS=10 ../oracle "$n" "$scene" "$noise" "$panel" "$mode" 0 0 <../table | ../host
                    sha256sum score
                ) >"validate-$mode/log" &
                pids+=("$!")
                if (( ${#pids[@]} == 2 )); then
                    for pid in "${pids[@]}"; do wait "$pid"; done
                    pids=()
                fi
            done
            for pid in "${pids[@]}"; do wait "$pid"; done
            for mode in $list; do
                cat "validate-$mode/log"
                gzip -c "validate-$mode/score" >>traces.gz
            done
        else
            for mode in $list; do
                echo CASE "$panel $scene $n $noise $mode $timed $rev"
                ./oracle "$n" "$scene" "$noise" "$panel" "$mode" "$timed" "$rev" <table | ./host
                sha256sum score
                if ((rev==0)); then gzip -c score >>traces.gz; fi
            done
        fi
    done
done
done
done
echo ARCHIVE
base64 traces.gz
