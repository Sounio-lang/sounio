#!/bin/bash
set -euo pipefail
ulimit -c 0
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c data.sha extra.sha count.sha
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp *.cubin count "$dir"
cat groups bank ids >"$dir/input"
cd "$dir"
for file in count*Flow16.cubin;do cp "$file" "${file#count}";done
./count <input
