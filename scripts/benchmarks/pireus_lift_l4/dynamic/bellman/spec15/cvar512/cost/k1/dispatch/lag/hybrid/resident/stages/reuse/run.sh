#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/freeze.sha256"
sed '/^int main(/,$d' "$p/../../../../../sweep.cpp" >sweep_reference.hpp
python3 "$p/emit.py"
for f in New*.ptx;do "$NVIDIA/bin/ptxas" -arch=sm_89 -O3 -v "$f" -o "${f%.ptx}.cubin";done 2>reuse-assembly.txt
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I"$NVIDIA/include" -I. "$p/reuse.cpp" -ldl -o reuse
sha256sum reuse New*.cubin $(awk '{print $2}' "$p/freeze.sha256") >reuse.sha
tar czf - $(awk '{print $2}' reuse.sha) reuse.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:25:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c reuse.sha
./reuse' | tee reuse.log
grep -qx PASS reuse.log
