#!/bin/bash
# Rebuild from cost fixtures and the analytical receipt, without prior panel binaries.
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
cost=${a%/k1/dispatch/*}
d=$cost/k1/dispatch
v=$d/lag/hybrid/resident
o=$v/stages/reuse/persist/occupancy
w=$o/hybrid/overlap/asymmetric/window
fixtures=$(realpath "$1")
receipt=$(realpath "$2")
if [[ -n $(ls -A) ]]; then
    echo 'Run in an empty build directory' >&2
    exit 1
fi
cp "$fixtures"/{inputs,expected,spec.cpp,Guard.ptx,Stress.ptx} .
cp "$receipt"/{policy,prior.json,geo.sha,protocol.sha,frozen.sha,tested.sha} .
(cd "$a"; sha256sum -c -) <protocol.sha
sed '/^int main(/,$d' "$cost/../replay.cpp" >oracle.hpp
sed -n '/                Stat st;/,/buf\[i+256\]=/p' "$cost/../replay.cpp" >features.inc
sed '/^int main(/,$d' "$cost/bench.cpp" >reference.hpp
sed '/^int main(/,$d' "$d/sweep.cpp" >sweep_reference.hpp
sed -n '/^sed -e/,/spec.cpp >stream.cpp/p' "$cost/fixtures.sh" | bash -e
g++ -O3 -static -fopenmp -I. "$o/hybrid/../../../../../../../../fresh.cpp" -o generateNew
python3 "$cost/layout.py"
python3 "$cost/k1/emit.py"
python3 "$d/probe.py"
sed -n '/^sed .* >Sentinel.ptx$/p' "$d/lag/hybrid/run.sh" | bash -e
for script in "$v/emit.py" "$v/stages/fuse.py" "$v/stages/reuse/emit.py" \
              "$o/emit.py" "$o/hybrid/guard.py" "$o/hybrid/overlap/emit.py" "$w/../emit.py"; do
    python3 "$script"
done
cp prior.json model.json
python3 "$w/two_wave/risk/emit.py"
cp "$receipt/model.json" .
python3 "$a/../../emit.py"
python3 "$a/../schedule.py" >schedule.txt
python3 "$a/geometry.py"
for f in $(awk '/cubin$/{print $2}' geo.sha); do
    flags=()
    case "$f" in
        StartB*|RetryB*|Guard*|Wave*|Resume*|RiskB*|ContinueB*|T64*) flags=(--maxrregcount=128) ;;
    esac
    name=${f%.cubin}
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 "${flags[@]}" "${name%_128}.ptx" -o "$f"
done
cp "$w/window.cpp" .
src=window
for f in "$w/two_wave/waves.patch" "$w/two_wave/risk/risk.patch" "$a/../../../value.patch" \
         "$a/../../confirm.patch" "$a/../ood.patch" "$a/geo.patch"; do
    out=$(basename "$f" .patch)
    patch -s "$src.cpp" -o "$out.cpp" < "$f"
    src=$out
done
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" geo.cpp -ldl -o geo
sha256sum -c frozen.sha
sha256sum -c geo.sha
