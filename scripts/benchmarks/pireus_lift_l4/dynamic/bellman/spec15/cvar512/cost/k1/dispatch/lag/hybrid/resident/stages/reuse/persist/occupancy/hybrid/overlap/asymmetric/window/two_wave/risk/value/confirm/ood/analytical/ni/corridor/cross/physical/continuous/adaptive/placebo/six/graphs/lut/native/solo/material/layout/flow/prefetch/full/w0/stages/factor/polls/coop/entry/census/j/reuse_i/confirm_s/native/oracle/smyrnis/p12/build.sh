#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
python3 "$d/check.py" "$root/bin/madaros-linux-x86_64" | tee checks
cat "$d/layout.cuh" >factor.cu
sed -n '/^template<int K> __device__ void setup/,$p' "$d/../factor32/factor.cu" |
    sed '/^SPECIALIZE([45])/d' >>factor.cu
python3 "$d/reference.py"
