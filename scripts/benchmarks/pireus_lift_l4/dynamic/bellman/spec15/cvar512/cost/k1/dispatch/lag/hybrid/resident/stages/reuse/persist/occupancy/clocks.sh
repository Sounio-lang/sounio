#!/bin/bash
# Diagnostic replay. Preserve the original cubins and avoid timing this build for speed.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c occupancy.sha
sha256sum -c "$p/probe.sha"
mkdir -p timers
cd timers
python3 "$p/clocks.py"
{
    for name in Fused GateMax16 GateSelect16 GateGatherMax16; do
        echo "$name"
        "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 "$name.ptx" -o "$name.cubin" 2>&1
    done
    for t in 64 128 256; do
        for c in 96 128 160 192 224; do
            f=T${t}_16_${c}
            echo "$f"
            "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 --maxrregcount="$c" "T${t}_16.ptx" -o "$f.cubin" 2>&1
        done
    done
} >clocks-assembly.txt
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I.. -I"$p" -I"$NVIDIA/include" clocks.cpp -ldl -o clocks
cp ../{inputs,expected,policy,holdout,GateMax.cubin,GateSelect.cubin,GateGatherMax.cubin,T*_250_*.cubin} .
sha256sum clocks $(awk '$2~/cubin$|^policy$|^inputs$|^expected$|^holdout$/{print $2}' ../occupancy.sha) >clocks.sha
tar czf - $(awk '{print $2}' clocks.sha) clocks.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:12:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
sha256sum -c clocks.sha
mv holdout fresh
./clocks' | tee clocks.log
grep -qx PASS clocks.log
