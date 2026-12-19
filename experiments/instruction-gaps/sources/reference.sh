#!/bin/bash
#SBATCH -p cpu-hpc
#SBATCH --qos=normal
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --chdir=/orangefs/training/claude/n10-arith-paper/instruction-gaps
#SBATCH --output=/orangefs/training/claude/n10-arith-paper/instruction-gaps/results/%x-%j.log
#SBATCH -J gaps-ref
set -euo pipefail
D=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
tar xf "$D/../.gaps-source.tar"
ulimit -s unlimited
export SOUNIO_STDLIB_PATH=$tmp/stdlib
sed -n '/^pub fn qwen3_fill_rope_table(/,/^}/p' stdlib/llm/qwen3.sio > original.txt
sed -n '/^pub fn qwen3_fill_rope_table(/,/^}/p' "$D/sources/rotary.cpp" | cmp original.txt -
audit=tests/llm/llm_v2_61440_audit.sio
# Retain the audit dependency graph. Insert only an optional dump entry path.
sed -i '/^use llm::qwen3::{/a\    qwen3_fill_rope_table,' "$audit"
sed -i "/^pub fn main()/r $D/sources/dump-entry.inc" "$audit"
compiler=/orangefs/training/llm-granite-n10/pin2-build-33022/madaros
"$compiler" check "$audit"
"$compiler" build "$audit" -o "$tmp/dump"
chmod +x ./dump
SOUNIO_DUMP_PATH="$tmp/ref.bin" ./dump
test "$(wc -c < ref.bin)" = 262144
cp ref.bin "$D/results/pinned-linux.bin"
sha256sum ref.bin
