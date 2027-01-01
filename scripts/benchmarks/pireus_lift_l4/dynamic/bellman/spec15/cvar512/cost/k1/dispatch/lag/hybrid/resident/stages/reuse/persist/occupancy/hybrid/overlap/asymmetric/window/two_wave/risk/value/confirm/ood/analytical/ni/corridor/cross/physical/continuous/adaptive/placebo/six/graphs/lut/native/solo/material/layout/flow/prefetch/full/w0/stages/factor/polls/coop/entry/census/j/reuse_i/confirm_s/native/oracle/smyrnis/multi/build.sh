#!/bin/bash
# Build the reference and private replay inputs from the S4 derivatives.
set -euo pipefail
d=$(dirname "$(realpath "$0")")
s=$(realpath "$d/..")
umask 077
mkdir -p refs
(
    cd refs
    python3 "$s/roi.py" "$1" >provenance
    cp "$2/fixed.ptx" .
    bash "$s/gain/build.sh"
)
python3 "$d/prepare.py" "$1" "$PWD/refs" |tee coverage
g++ -std=c++17 -x c++ -ffp-contract=off -O2 "$d/panel.cu" -o cpu
cat data warm var | ./cpu >ref.cpu
sed '/^base = alloc/,$d' "$s/five/run.py" >run.py
cat "$d/launch.py" >>run.py
