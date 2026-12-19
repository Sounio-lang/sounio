#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
sed '/^int main(/,$d' "$p/../../../../../../../sweep.cpp" >sweep_reference.hpp
python3 "$p/emit.py"
files=()
for t in 64 128 256; do
    for c in 96 128 160 192 224; do
        for len in 16 250; do
            f=T${t}_${len}_${c}
            echo "$f"
            "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 --maxrregcount="$c" "T${t}_${len}.ptx" -o "$f.cubin" 2>&1
            files+=("$f.cubin")
        done
    done
done >sweep-assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" "$p/sweep.cpp" -ldl -o occupancy
sha256sum occupancy "${files[@]}" $(awk '{print $2}' "$p/base.sha") >occupancy.sha
tar czf - $(awk '{print $2}' occupancy.sha) occupancy.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:35:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
grep RmProfiling /proc/driver/nvidia/params || true
sha256sum -c occupancy.sha
mv holdout fresh
./occupancy' | tee occupancy.log
grep -qx PASS occupancy.log
