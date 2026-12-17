#!/bin/bash
set -eo pipefail
trap 'echo $? > run.exit' EXIT
test ! -e prj_hr106_hr9
sha256sum -c input.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
vitis-run --mode hls --tcl hr106.tcl > hr106.log 2>&1
sha256sum -c input.sha256
