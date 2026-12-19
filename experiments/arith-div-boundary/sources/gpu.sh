#!/bin/bash
#SBATCH -p gpu-orangefs
#SBATCH --gres=gpu:gb10:1
#SBATCH --qos=gpuorangefs
#SBATCH --time=00:10:00
#SBATCH --mem=1G
#SBATCH -J divb-gpu
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/div-boundary
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/div-boundary/%x-%j.log
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
hostname
nvidia-smi --query-gpu=name,driver_version,uuid --format=csv
owners=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader)
[[ -z $owners ]] || { echo "GPU already in use"; exit 3; }
g++ -O2 -std=c++23 sources/gpu.cpp -lcuda -o "$tmp/gpu"
g++ -O2 -std=c++23 sources/compare.cpp -o "$tmp/compare"
"$tmp/gpu"
for mode in on off; do
    rule=A
    if [[ $mode == off ]]; then rule=G; fi
    status=0
    "$tmp/compare" "$rule" gpu-$mode.txt > gpu-$mode-summary.txt || status=$?
    (( status <= 1 ))
done
