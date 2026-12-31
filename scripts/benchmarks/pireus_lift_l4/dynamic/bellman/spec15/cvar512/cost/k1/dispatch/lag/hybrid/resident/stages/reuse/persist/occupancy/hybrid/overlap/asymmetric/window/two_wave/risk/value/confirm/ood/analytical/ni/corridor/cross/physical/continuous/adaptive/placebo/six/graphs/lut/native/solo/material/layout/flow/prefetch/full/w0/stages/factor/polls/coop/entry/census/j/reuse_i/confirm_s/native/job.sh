#!/bin/bash
set -euo pipefail
ulimit -c 0
if [[ -n ${GP2_ORACLE_DIR:-} ]]; then
    GP2_ORACLE_DIR=$(realpath "$GP2_ORACLE_DIR")
fi
for c in 0 1 2 3 4; do
    cd "$c"
    ln -sf ../*.cubin ../confirm ../inputs ../expected ../policy ../schedule.txt .
    if [[ -z ${GP2_ORACLE_DIR:-} ]]; then ln -sf ../oracle .; fi
    id="${SLURM_JOB_ID:-l4}-$c"
    echo "$id" >jobid
    (
        echo JOB="$id"
        nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
        sha256sum -c ../confirm.sha ../frozen.sha
        if [[ -n ${GP2_ORACLE_DIR:-} ]]; then
            date +%s%N >cpu.begin
            bash "$GP2_ORACLE_DIR/run.sh" "$GP2_ORACLE_DIR"
            date +%s%N >cpu.end
        else
            sha256sum -c panel.sha
            ./oracle "$(cat cohort)" >oracle.log
            sha256sum -c data.sha
        fi
        nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.memory --format=csv -lms 500 >job.sensors &
        mon=$!
        trap 'kill "$mon" 2>/dev/null || true' EXIT
        date +%s%N >host.begin
        cat size groups bank ids cohort | ./confirm
        date +%s%N >host.end
    ) >job.log 2>job.err
    test "$(tail -1 job.log)" = PASS
    gzip job.log job.sensors groups oracle.log
    rm ids bank
    echo "$id PASS"
    cd ..
done
