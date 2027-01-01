#!/bin/bash
set -euo pipefail
umask 077
d=$(dirname "$(realpath "$0")")
python3 "$d/prepare.py" "$1"
python3 "$d/fixtures.py"
sed '/^buffers =/,$d' "$1/run.py" >run.py
cat "$d/timing.py" >>run.py
nvcc -std=c++17 -arch=compute_89 -ptx "$d/scale.cu" -o scale.ptx
