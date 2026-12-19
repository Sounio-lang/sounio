#!/bin/bash
#SBATCH -p gpu-orangefs
#SBATCH --qos=gpuorangefs
#SBATCH --gres=gpu:gb10:1
#SBATCH --time=00:10:00
#SBATCH --mem=1G
#SBATCH -J gaps-ptx
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/instruction-gaps
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/instruction-gaps/results/%x-%j.log
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
hostname
nvidia-smi --query-gpu=name,driver_version,uuid --format=csv
owners=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader)
[[ -z $owners ]]
g++ -std=c++23 -O2 sources/standalone.cpp -lcuda -o "$tmp/run"
"$tmp/run" ../underflow-apple-arm-2026-12-16/x86.txt results/gb10.txt
