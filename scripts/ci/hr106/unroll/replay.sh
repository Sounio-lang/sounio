#!/bin/bash
set -eo pipefail
trap 'echo $? > replay.exit' EXIT
sha256sum -c input.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
vitis-run --mode hls --tcl replay.tcl > replay.log 2>&1
grep -F 'co-simulation finished: PASS' replay.log
sha256sum -c input.sha256
