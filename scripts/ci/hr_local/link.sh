#!/bin/bash
set -eo pipefail
trap 'echo $? > link.exit' EXIT
test ! -e resident.hw.xclbin
python3 audit.py > synthesis.json
sha256sum hr*.cpp hr*.xo link.cfg constrain.tcl report.tcl > linked.sha256
source /opt/amd/2025.1/Vitis/settings64.sh
platform=xilinx_u250_gen3x16_xdma_4_1_202210_1
v++ -l --target hw --platform "/opt/xilinx/platforms/$platform/$platform.xpfm" \
 --kernel_frequency 150 --config link.cfg --save-temps \
 --vivado.synth.jobs 3 --vivado.impl.jobs 2 \
 --vivado.prop run.impl_1.STEPS.OPT_DESIGN.TCL.PRE="$PWD/constrain.tcl" \
 --vivado.prop run.impl_1.STEPS.ROUTE_DESIGN.TCL.POST="$PWD/report.tcl" \
 --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true \
 --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore \
 -o resident.hw.xclbin hr16_fwd.xo hr16_inv.xo hr32_fwd.xo hr32_inv.xo
sha256sum -c linked.sha256
xclbinutil --info --input resident.hw.xclbin > resident.info
sha256sum resident.hw.xclbin > bit.sha256
