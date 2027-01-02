#!/bin/bash
# Generate the p12 comparison inputs in a private scratch directory.
set -euo pipefail
d=$(dirname "$(realpath "$0")")
root=$(git -C "$d" rev-parse --show-toplevel)
cc=$(realpath "$1")
export SOUNIO_STDLIB_PATH="$root/stdlib"
ulimit -s unlimited
"$cc" --emit-pireus12-ptx >native.ptx
grep -qx '// live mask 61695' native.ptx
if "$cc" --emit-pireus12-ptx --with-gate >reject.log 2>&1; then exit 1; fi
grep -q 'twelve distinct live coordinates' reject.log
if grep -q '.visible .entry' reject.log; then exit 1; fi
# Keep CUDA controls 0 and 2. Drop the old generated arm and its header.
sed '/^#include "slots.h"/d; /if constexpr(K==3)/d' "$d/../p12/layout.cuh" >controls.cu
sed -n '/^template<int K> __device__ void setup/,$p' "$d/../factor32/factor.cu" |
    sed '/^SPECIALIZE([1345])/d' >>controls.cu
cp "$d/config.py" .
# Both packed implementations use the independent full-to-compact CPU image.
sed -e 's/for k in range(4):/for k in range(3):/' -e 's/if k>=2:/if k>=1:/' "$d/../p12/reference.py" >reference.py
python3 reference.py
