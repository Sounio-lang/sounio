#!/bin/bash
# Exploratory replay of the same first 250 batches. Independent of primary timing.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c tested.sha
mkdir -p sensitivity
cd sensitivity
cp ../{*.ptx,*.hpp,*.inc,spec.cpp,policy} .
cp $(awk '$2!="asym" {print "../"$2}' ../tested.sha) .
sed 's/42\.08/59.76/g' "$p/emit.py" >emit.py
sed 's/42\.08/59.76/g;s/2,4,8,16,32,64/2,4,8/' "$p/asym.cpp" >asym.cpp
python3 emit.py
"$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 Veto.ptx -o Veto.cubin 2>sensitivity-assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" asym.cpp -ldl -o asym
sha256sum $(awk '{print $2}' ../tested.sha) >sensitivity.sha
tar czf - $(awk '{print $2}' sensitivity.sha) sensitivity.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:06:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c sensitivity.sha
mv unseen fresh
./asym' | tee sensitivity.log
grep -qx PASS sensitivity.log
