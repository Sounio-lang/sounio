#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/freeze.sha256"
python3 "$p/fuse.py"
python3 "$p/clocks.py"
: >clock-assembly.txt
for name in Clock{Sentinel,Fused,Route}; do
    echo "$name" >>clock-assembly.txt
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin" 2>>clock-assembly.txt
done
# Reuse the exact stream construction, up to the CPU S4 lookup.
sed -n '/^        auto regime=cycle/,/^        fields\[0\]=/p' "$p/stages.cpp" >clock-batch.inc
sed '/^int main(/,$d' "$p/stages.cpp" >clock-header.hpp
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$p/clock.cpp" -ldl -o clock-run
sha256sum clock-run Clock{Sentinel,Fused,Route}.cubin fresh policy >clock.sha
tar czf - $(awk '{print $2}' clock.sha) clock.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=4G -t 00:10:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c clock.sha
./clock-run' | tee clock.log
grep -qx PASS clock.log
