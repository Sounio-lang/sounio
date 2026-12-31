#!/bin/bash
set -eo pipefail
trap 'echo $? > map.exit' EXIT
test "$(cat run.exit)" = 0
sha256sum -c input.sha256
source /opt/amd/2025.1/Vivado/settings64.sh
sha256sum map.tcl map.sh prj_*/solution1/syn/verilog/*.v > mapping.sha256
vivado -mode batch -source map.tcl -log mapping.log -journal mapping.jou
sha256sum -c mapping.sha256
