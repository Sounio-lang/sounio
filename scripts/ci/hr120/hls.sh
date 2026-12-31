#!/bin/bash
set -eo pipefail
trap 'echo $? > hls.exit' EXIT
test ! -e prj_recover_frame
sha256sum -c input.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
vitis-run --mode hls --tcl flow.tcl > hls.log 2>&1
grep -F 'C/RTL co-simulation finished: PASS' hls.log
sha256sum -c input.sha256
