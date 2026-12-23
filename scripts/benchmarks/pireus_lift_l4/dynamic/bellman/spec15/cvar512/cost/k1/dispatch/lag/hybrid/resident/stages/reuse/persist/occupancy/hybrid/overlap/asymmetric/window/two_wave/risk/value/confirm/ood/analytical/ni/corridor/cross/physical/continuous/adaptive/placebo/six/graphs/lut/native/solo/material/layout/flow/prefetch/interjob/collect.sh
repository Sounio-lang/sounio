#!/bin/bash
set -euo pipefail
bridge=$1
remote=$2
while read -r id; do
    while true; do
        state=$(slurm-live sacct -X -j"$id" -nPo state </dev/null)
        case "$state" in
          COMPLETED) break;;
          PENDING|RUNNING|COMPLETING|'') sleep 30;;
          *) echo "$id $state"; exit 1;;
        esac
    done
    for suffix in log sensors; do
        bash "$bridge" gzip -cn "$remote/$id.$suffix" >"$id.$suffix.gz" </dev/null
        gzip -t "$id.$suffix.gz"
    done
    test "$(gzip -dc "$id.log.gz" |tail -1)" = PASS
    echo "$id PASS"
done <jobs
slurm-live sacct -X -j"$(paste -sd, jobs)" -nPo JobID,State,Elapsed,ExitCode,NodeList >accounting.txt
