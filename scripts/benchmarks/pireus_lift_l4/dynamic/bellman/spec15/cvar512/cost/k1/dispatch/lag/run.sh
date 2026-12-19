#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$x/freeze.sha256"
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 "$x/count.ptx" -o count.cubin
sed '/^int main(/,$d' "$x/../sweep.cpp" >sweep_reference.hpp
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$x/lag.cpp" -ldl -o lag
sha256sum lag count.cubin {Max,Select,GatherMax,Probe16,Max16,Select16,GatherMax16}.cubin fresh inputs expected policy >lag.sha
tar czf - $(awk '{print $2}' lag.sha) lag.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:15:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c lag.sha
./lag' | tee lag.log
grep -qx PASS lag.log
