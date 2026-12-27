#!/bin/bash
# Use a direct native stage, the new HLS audit, and one existing implementation.
set -euo pipefail
a=$(dirname "$(realpath "$0")")
stage=$(realpath "$1")
fresh=$(realpath "$2")
rtl=$(realpath "$3")
build=$(realpath "$4")
receipts=$(realpath "$5")
run=$(realpath "$6")
python3 -B "$a/reuse.py" "$stage" "$fresh" "$rtl" "$build" "$receipts"
cp "$stage"/v{16,32}.txt "$run/"
bash "$a/stage.sh" "$build" "$receipts/simulation.json" "$run" "$stage/inputs.sha256"
cmp "$run/route.json" "$receipts/route.json"
