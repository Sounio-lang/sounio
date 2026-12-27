#!/bin/bash
set -eo pipefail
trap 'echo $? > link.exit' EXIT
sha256sum -c input.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
test ! -e hr9.hw.xclbin
v++ -c -k hr9 --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1 -o hr9.hw.xo hr9.cpp
v++ -l --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1 --kernel_frequency 250 --vivado.synth.jobs 12 --vivado.impl.jobs 12 --save-temps \
 --vivado.prop run.impl_1.STEPS.OPT_DESIGN.TCL.PRE="$PWD/constrain.tcl" \
 --vivado.prop run.impl_1.STEPS.ROUTE_DESIGN.TCL.POST="$PWD/report.tcl" \
 --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true \
 --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore \
 -o hr9.hw.xclbin hr9.hw.xo
xclbinutil --info --input hr9.hw.xclbin > hr9.info
sha256sum hr9.hw.xclbin > bit.sha256
