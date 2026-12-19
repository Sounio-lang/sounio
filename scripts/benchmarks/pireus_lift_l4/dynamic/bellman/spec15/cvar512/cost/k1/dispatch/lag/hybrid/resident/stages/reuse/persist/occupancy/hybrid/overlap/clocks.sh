#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c tested.sha
mkdir -p trace
cd trace
cp $(awk '$2!="overlap"{print "../"$2}' ../tested.sha) .
python3 "$p/clocks.py"
for f in Publish StartB16 StartD16;do
    flags=()
    if [[ $f == StartB16 ]]; then flags+=(--maxrregcount=128);fi
    "$NVIDIA/bin/ptxas" -v -arch=sm_89 -O3 "${flags[@]}" "$f.ptx" -o "$f.cubin"
done 2>clock-assembly.txt
g++ -std=c++17 -O3 -static-libstdc++ -static-libgcc -I.. -I"$NVIDIA/include" clock.cpp -ldl -o clock
sha256sum clock $(awk '$2!="overlap"{print $2}' ../tested.sha) >clock.sha
tar czf - $(awk '{print $2}' clock.sha) clock.sha | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:05:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
sha256sum -c clock.sha
mv newpanel fresh
./clock' | tee clock.log
grep -qx PASS clock.log
