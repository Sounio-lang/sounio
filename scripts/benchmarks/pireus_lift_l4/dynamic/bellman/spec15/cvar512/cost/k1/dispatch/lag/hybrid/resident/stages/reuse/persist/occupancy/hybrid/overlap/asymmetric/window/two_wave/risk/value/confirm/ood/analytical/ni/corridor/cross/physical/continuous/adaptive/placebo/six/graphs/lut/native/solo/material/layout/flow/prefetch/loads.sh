#!/bin/bash
# Static load sites for this pinned SM89 binary set. Keep the warnings
# from nvdisasm on stderr (it disables control-flow analysis).
set -euo pipefail
for i in {0..7}; do
    echo "Flow$i"
    "$NVIDIA/bin/nvdisasm" "Flow$i.cubin" | grep -E 'LDG.E(.S16)? ' | grep -vE '/\*00|0x88'
done
