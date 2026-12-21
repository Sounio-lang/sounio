#!/bin/bash
set -eo pipefail
trap 'echo $? > link.exit' EXIT
test "$(cat hls.exit)" = 0
sha256sum -c input.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
test ! -e recover_frame.hw.xclbin
v++ -c -k recover_frame --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1 -o recover_frame.hw.xo recover_frame.cpp
v++ -l --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1 --kernel_frequency 250 --vivado.synth.jobs 4 --vivado.impl.jobs 4 --save-temps \
 --vivado.prop run.impl_1.STEPS.OPT_DESIGN.TCL.PRE="$PWD/constrain.tcl" \
 --vivado.prop run.impl_1.STEPS.ROUTE_DESIGN.TCL.POST="$PWD/report.tcl" \
 --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true \
 --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore \
 -o recover_frame.hw.xclbin recover_frame.hw.xo
xclbinutil --info --input recover_frame.hw.xclbin > recover_frame.info
sha256sum recover_frame.hw.xclbin > bit.sha256
