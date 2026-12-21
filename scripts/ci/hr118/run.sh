#!/bin/bash
set -eo pipefail
trap 'echo $? > run.exit' EXIT
sha256sum -c input.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
for VARIANT in packed_bram packed_uram dense_bram dense_uram; do
    export VARIANT
    test ! -e "prj_$VARIANT"
    vitis-run --mode hls --tcl flow.tcl > "$VARIANT.log" 2>&1
    grep -F 'co-simulation finished: PASS' "$VARIANT.log"
done
sha256sum -c input.sha256
