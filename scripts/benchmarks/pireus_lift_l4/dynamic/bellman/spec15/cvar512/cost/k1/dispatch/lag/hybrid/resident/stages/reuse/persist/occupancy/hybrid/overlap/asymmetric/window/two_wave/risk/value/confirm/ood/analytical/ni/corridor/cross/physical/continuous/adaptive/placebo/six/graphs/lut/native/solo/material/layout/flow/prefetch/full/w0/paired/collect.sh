#!/bin/bash
# Run from scratch root with remote.sh and output directory.
set -euo pipefail
h=$2
for c in {0..4}; do
    while ! test -s "$c/jobid"; do sleep 10; done
    id=$(cat "$c/jobid")
    until test -s "$c/accounting"; do
        if info=$(slurm-live scontrol show job "$id" -o); then
            case "$info" in
                *JobState=COMPLETED*)
                    echo "$info" |tr ' ' '\n' |grep -E '^(JobId|JobState|NodeList|StartTime|EndTime|RunTime|ExitCode)=' |paste -sd' ' >"$c/accounting";;
                *JobState=PENDING*|*JobState=RUNNING*|*JobState=COMPLETING*) sleep 25;;
                *) echo "$info"; exit 1;;
            esac
        else
            sleep 15
        fi
    done
    grep -q "JobId=$id JobState=COMPLETED ExitCode=0:0" "$c/accounting"
    if test -s "$h/$c/job.err.gz" && test "$(gzip -dc "$h/$c/job.log.gz" | tail -1)" == PASS; then
        continue
    fi
    mkdir -p "$h/$c"
    cp "$c"/{shadow.sha,jobid} "$h/$c"
    for suffix in log sensors err;do
        bash "$1" gzip -cn "$(cat "$c/remote_dir")/$id.$suffix" >"$h/$c/job.$suffix.gz"
    done
    test "$(gzip -dc "$h/$c/job.log.gz"|tail -1)" == PASS
    gzip -dc "$h/$c/job.err.gz" |grep -Fx "$(cat "$c/stats")"
    echo "$id PASS"
done
cat ?/accounting >"$h/accounting.txt"
cd "$h"
sha256sum ?/*.gz >logs.sha
