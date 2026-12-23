#!/bin/bash
set -euo pipefail
ulimit -c 0
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c frozen.sha panel.sha
./oracle "$(cat cohort)" >oracle.log
sha256sum -c data.sha
cat size groups bank ids >input
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.memory --format=csv -lms 200 >"$SLURM_JOB_ID.sensors" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; rm -f input' EXIT
./w0 <input
