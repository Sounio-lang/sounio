#!/bin/bash
# Collect after the native job. The analysis runs outside both benchmark stages.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
original=$(realpath "$1")
device=$2
out=$(realpath -m "$3")
export OPENBLAS_NUM_THREADS=2
[[ ! -e oracle && ! -L oracle ]]
if grep -Eq '[[:space:]]oracle$' frozen.sha; then exit 2; fi
test ! -s errors
for manifest in runtime.sha confirm.sha frozen.sha; do
    while read -r hash name; do
        grep -Fxq "$name: OK" progress
    done <"$manifest"
done
python3 -B "$here/analyze.py" "$original" "$device"
mkdir -p "$out"
cp validation.csv results.csv slots.csv jobs.csv runtime.sha confirm.sha frozen.sha "$out/"
echo 'panel,cpu_seconds,host_seconds' >"$out/durations.csv"
for i in {0..4};do
    grep -Fxq "$(cat "$i/jobid") PASS" progress
    mkdir -p "$out/$i"
    cp "$i/paired.npy" "$out/$i/"
    cpu=$(( $(cat "$i/cpu.end") - $(cat "$i/cpu.begin") ))
    host=$(( $(cat "$i/host.end") - $(cat "$i/host.begin") ))
    ((cpu > 0 && host > 0))
    printf '%d,%d,%d\n' "$i" "$cpu" "$host" |
        awk -F, '{printf "%d,%.9f,%.9f\n",$1,$2/1e9,$3/1e9}' >>"$out/durations.csv"
done
cd "$out"
sha256sum */paired.npy *.csv >replay.sha
python3 -B "$here/analyze.py"
sha256sum -c replay.sha
