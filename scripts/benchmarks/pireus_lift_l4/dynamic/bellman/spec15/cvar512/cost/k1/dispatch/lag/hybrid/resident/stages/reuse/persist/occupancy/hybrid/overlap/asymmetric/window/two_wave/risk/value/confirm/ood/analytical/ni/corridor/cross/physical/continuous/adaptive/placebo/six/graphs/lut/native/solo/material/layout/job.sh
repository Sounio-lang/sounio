#!/bin/bash
set -euo pipefail
ulimit -c 0
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c inputs.sha layout.sha
dir=$(mktemp -d)
store=$PWD
trap 'rm -rf "$dir"' EXIT
cp *.cubin run "$dir"
cat groups bank ids >"$dir/input"
cd "$dir"
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.memory --format=csv -lms 200 >"$store/$SLURM_JOB_ID.sensors" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; rm -rf "$dir"' EXIT
./run <input
