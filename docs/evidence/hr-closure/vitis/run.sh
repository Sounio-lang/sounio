#!/bin/bash
source /opt/amd/2025.1/Vitis/settings64.sh
set -eo pipefail
sha256sum k*.cpp test.cpp check.tcl
for DIM in 16 32; do
  name=clinical_pk_fpga_step
  if [[ $DIM = 32 ]]; then name=clinical_32d_circ28_step; fi
  for TOP in "$name" "${name}__rev_inv"; do
    export DIM TOP
    echo "$TOP start"
    if [[ "${INVERSE_ONLY:-0}" == 1 && "$TOP" == "$name" ]]; then continue; fi
    vitis-run --mode hls --tcl check.tcl >"$TOP.log" 2>&1
    echo "$TOP rc=$?"
  done
done
