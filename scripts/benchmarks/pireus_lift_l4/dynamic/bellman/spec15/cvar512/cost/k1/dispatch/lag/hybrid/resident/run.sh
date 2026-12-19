#!/bin/bash
set -euo pipefail
v=$(cd "$(dirname "$0")" && pwd)
x=$(cd "$v/../.." && pwd)
sha256sum -c "$x/freeze.sha256"
sed '/^int main(/,$d' "$x/../sweep.cpp" >sweep_reference.hpp
python3 "$v/emit.py"
: >resident-assembly.txt
files=()
for name in Gate{Max,Select,GatherMax,Max16,Select16,GatherMax16,Probe16} Route; do
    echo "$name" >>resident-assembly.txt
    "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$name.ptx" -o "$name.cubin" 2>>resident-assembly.txt
    files+=("$name.cubin")
done
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$v/resident.cpp" -ldl -o resident
sha256sum resident "${files[@]}" Sentinel.cubin count.cubin {Max,Select,GatherMax,Probe16,Max16,Select16,GatherMax16}.cubin fresh inputs expected policy >resident.sha
tar czf - $(awk '{print $2}' resident.sha) resident.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:25:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c resident.sha
./resident' | tee resident.log
grep -qx PASS resident.log
