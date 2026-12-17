#!/usr/bin/env bash
# On the Vitis host, run from a freshly prepared directory.
set -eo pipefail
test ! -e rtl && test ! -e prj_hr106_hr9 || { echo "use a fresh directory" >&2; exit 1; }
bash run.sh
if [[ -f replay.tcl ]]; then
    bash replay.sh
fi
mkdir rtl
cp hr106.log run.exit rtl/
if [[ -f replay.tcl ]]; then
    cp replay.log replay.exit rtl/
fi
(cd prj_hr106_hr9/solution1 && tar cf - csim/report syn/report syn/verilog sim/report sim/tv) | tar xf - -C rtl
sha256sum -c input.sha256
