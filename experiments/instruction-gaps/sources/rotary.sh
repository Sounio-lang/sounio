#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=normal
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/instruction-gaps
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/instruction-gaps/results/%x-%j.log
#SBATCH -J gaps-rotary
set -euo pipefail
D=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
export ZIG_GLOBAL_CACHE_DIR=$tmp/cache ZIG_LOCAL_CACHE_DIR=$tmp/local
zig=/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig
"$zig" c++ -std=c++23 -O2 -ffp-contract=off "$D/sources/rotary.cpp" -o rotary
./rotary > computed.sha256
sha256sum -c computed.sha256
cp rotary-{used,full}.bin computed.sha256 "$D/results/"
cmp rotary-full.bin "$D/results/pinned-linux.bin"
