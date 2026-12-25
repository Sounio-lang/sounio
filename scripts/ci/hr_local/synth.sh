#!/bin/bash
source /opt/amd/2025.1/Vitis/settings64.sh
set -eu
test "$#" -gt 0
status=0
for top in "$@"; do
    export TOP=$top
    rc=0
    vitis-run --mode hls --tcl synth.tcl > "$top.synth.log" 2>&1 || rc=$?
    echo "$rc" > "$top.exit"
    if (( rc )); then status=1; fi
done
exit "$status"
