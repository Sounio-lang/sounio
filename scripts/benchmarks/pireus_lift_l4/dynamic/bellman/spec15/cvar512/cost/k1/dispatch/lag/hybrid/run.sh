#!/bin/bash
set -euo pipefail
y=$(cd "$(dirname "$0")" && pwd)
x=$(dirname "$y")
sha256sum -c "$x/freeze.sha256"
sed 's/    shr.u32 %tmp,%nc,12;/    mov.u32 %idx,%nctaid.x; shr.u32 %tmp,%nc,5; div.u32 %tmp,%tmp,%idx;/' Probe16.ptx >Sentinel.ptx
grep -q '%nctaid.x' Sentinel.ptx
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 Sentinel.ptx -o Sentinel.cubin
"$NVIDIA/bin/ptxas" -arch=sm_89 -O3 "$x/count.ptx" -o count.cubin
sed '/^int main(/,$d' "$x/../sweep.cpp" >sweep_reference.hpp
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$y/hybrid.cpp" -ldl -o hybrid
sha256sum hybrid Sentinel.cubin count.cubin {Max,Select,GatherMax,Probe16,Max16,Select16,GatherMax16}.cubin fresh inputs expected policy >hybrid.sha
tar czf - $(awk '{print $2}' hybrid.sha) hybrid.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:25:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c hybrid.sha
./hybrid' | tee hybrid.log
grep -qx PASS hybrid.log
