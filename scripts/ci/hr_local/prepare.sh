#!/bin/bash
# Run at repository root with the selected Madaros and a fresh staging directory.
set -euo pipefail
a=scripts/ci/hr_local
mkdir "$1"
out=$(realpath "$1")
ulimit -s 1048576
export MADAROS_STACK_KB=1048576 SOUNIO_STDLIB_PATH="$PWD/stdlib"
python3 "$a/oracle.py" "$out"
for d in 16 32; do
    name=reversible_clinical
    if [[ $d == 32 ]]; then name=r5_pathion32; fi
    ./bin/souc compile "examples/fpga/adr037_${name}_u250.sio" -t fpga-u250 -o "$out/k$d.cpp" >"$out/k$d.log" 2>&1
    grep -q SIO_FPGA_EMIT_OK "$out/k$d.log"
    for dir in fwd inv; do
        top=hr${d}_$dir
        ./bin/souc compile "examples/fpga/adr037_${name}_u250.sio" \
          -t "fpga-u250-resident-$dir" -o "$out/$top.cpp" >"$out/$top.log" 2>&1
        grep -Fx "SIO_FPGA_RESIDENT_OK $dir" "$out/$top.log"
        grep -F "extern \"C\" void $top(" "$out/$top.cpp"
    done
    ./bin/souc compile "$out/native$d.sio" -o "$out/native$d" >"$out/native$d.log" 2>&1
    chmod +x "$out/native$d"
    "$out/native$d" >"$out/v$d.txt"
    g++ -std=c++17 -O2 -ffp-contract=off -DDIM="$d" -I"$out" "$a/check.cpp" -o "$out/check$d"
    "$out/check$d" <"$out/v$d.txt"
done
cp "$a"/{*.tcl,*.sh,link.cfg,tb.cpp,audit.py,route.py} "$out"
(cd "$out" && sha256sum k*.cpp hr*.cpp native*.sio v*.txt tb.cpp > inputs.sha256)
