#!/bin/bash
set -euo pipefail
ulimit -c 0
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c data.sha
sha256sum -c elf.sha
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp *.cubin solo "$dir"
cat groups bank ids >"$dir/input"
cd "$dir"
./solo <input
for i in 1 2 3 4 5; do ./solo --once <input; done
# Negative control. Flip one byte in record zero's full CPU state.
pos=$((108472+776))
old=$(od -An -tu1 -N1 -j "$pos" input)
printf "\\$(printf '%03o' $((old^1)))" | dd of=input bs=1 seek="$pos" conv=notrunc status=none
rc=0
./solo <input >negative || rc=$?
cat negative
grep -qx 'diff 0 4' negative
echo "negative_rc=$rc"
echo COMPLETE
