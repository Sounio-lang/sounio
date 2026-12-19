#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
if [[ $1 == fit ]]; then
    sha256sum -c "$p/base.sha"
    sed '/^int main(/,$d' "$p/../../../../../../sweep.cpp" >sweep_reference.hpp
    python3 "$p/emit.py"
    for f in Persist{,16}.ptx; do
        "$NVIDIA/bin/ptxas" -v -arch=sm_89 "$f" -o "${f%.ptx}.cubin"
    done 2>assembly.txt
    g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" "$p/persist.cpp" -ldl -o persist
    sha256sum persist Persist{,16}.cubin $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >core.sha
    cut=-1
    data=fresh
else
    test "$1" = test
    sha256sum -c frozen.sha
    cut=$(cat threshold)
    data=holdout
fi
sha256sum -c core.sha
cp core.sha "$1.sha"
sha256sum "$data" >>"$1.sha"
tar czf - $(awk '{print $2}' "$1.sha") "$1.sha" | slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox --gres=gpu:l4:1 -n1 -c4 --mem=7G -t 00:20:00 -D /tmp bash -c '
set -eu
d=$(mktemp -d)
trap "rm -rf $d" EXIT
cd "$d"; tar xzf -
echo JOB=$SLURM_JOB_ID
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
sha256sum -c "$1.sha"
if [ "$1" = test ]; then mv holdout fresh; fi
./persist "$2"' bench "$1" "$cut" | tee "$1.log"
grep -qx PASS "$1.log"
