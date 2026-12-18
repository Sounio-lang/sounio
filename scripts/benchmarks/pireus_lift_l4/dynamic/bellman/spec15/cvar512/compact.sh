#!/bin/bash
# Supply the four completed cache directories in ascending order.
set -euo pipefail
tar czf - replay | slurm-live srun -p cpu-ops -n1 -c2 --mem=1G -t 00:10:00 -D /tmp bash -c '
set -euo pipefail
echo JOB=$SLURM_JOB_ID
cd "$1"
tar xzf -
for start in {1020..1524..8}; do
    idx=$((1+(start-1020)/128))
    until [[ -s "${!idx}/ready$start" ]] && [[ $(wc -l <"${!idx}/ready$start") == 2 ]]; do sleep 3; done
    (cd "${!idx}"; sha256sum --quiet -c ready"$start"; cat ready"$start")
done
./replay pack "$@"
sha256sum events.csv records >inputs.sha256
wc -l events.csv
cat inputs.sha256' pack "$@" | tee compact.log
