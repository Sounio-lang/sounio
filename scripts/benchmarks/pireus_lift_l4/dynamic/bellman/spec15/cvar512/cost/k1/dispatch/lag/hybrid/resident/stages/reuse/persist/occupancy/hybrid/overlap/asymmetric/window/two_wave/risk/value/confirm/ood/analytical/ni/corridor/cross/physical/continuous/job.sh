#!/bin/bash
set -euo pipefail
export TZ=UTC
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c tested.sha
store=$PWD
work=$(mktemp -d)
cp $(awk '{print $2}' tested.sha) tested.sha "$work"
cd "$work"
sha256sum -c tested.sha
stdbuf -oL nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms 100 >"$store/sensors.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; rm -rf "$work"' EXIT
sleep 1
kill -0 "$mon"
head -1 "$store/sensors.csv"
for block in 0 1 2 3;do
    panels=(44277 44507)
    if (( block%2 ));then panels=(44507 44277);fi
    for panel in "${panels[@]}";do
        name=$panel-$block
        ln -sfn "panel$panel" fresh
        echo START "$name" "$(date -u +%FT%TZ)"
        ./continuous "$panel" "$block" >"$store/$name.log"
        grep -qx PASS "$store/$name.log"
        kill -0 "$mon"
        echo END "$name" "$(date -u +%FT%TZ)"
        (cd "$store";sha256sum "$name.log" >>logs.sha)
    done
done
sleep 1
kill "$mon"
wait "$mon" || true
(cd "$store";sha256sum sensors.csv >>logs.sha)
echo PASS
