#!/bin/bash
set -euo pipefail
h=$2
mkdir -p "$h"
for c in {0..4}; do
    while ! test -s "$c/jobid"; do sleep 10; done
    id=$(cat "$c/jobid")
    while true; do
        state=$(slurm-live sacct -X -j"$id" -nPo state)
        case "$state" in
            COMPLETED) break;;
            RUNNING|PENDING|COMPLETING|'') sleep 25;;
            *) echo "$id $state"; exit 1;;
        esac
    done
    mkdir -p "$h/$c"
    cp "$c"/{panel.sha,data.sha,jobid,seeds.csv} "$h/$c"
    for suffix in log sensors;do
        bash "$1" gzip -cn "$(cat "$c/remote_dir")/$id.$suffix" >"$h/$c/job.$suffix.gz"
    done
    gzip -cn "$c/oracle.log" >"$h/$c/oracle.log.gz"
    gzip -cn "$c/groups" >"$h/$c/groups.gz"
    test "$(gzip -dc "$h/$c/job.log.gz"|tail -1)" == PASS
    echo "$id PASS"
done
slurm-live sacct -X -j"$(cat ?/jobid|paste -sd,)" -nPo JobID,State,Elapsed,ExitCode,NodeList >"$h/accounting.txt"
awk 'NF==3 && $1~/^[0-4]$/ && $2~/^[0-9]+$/ {print $1","$2","$3}' gen.log|sort -t, -k1n -k2n > "$h/generation.csv"
sha256sum generate generator.cpp offset.cpp >"$h/generation.sha"
cd "$h"
sha256sum ?/*.gz >logs.sha
