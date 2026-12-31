#!/bin/bash
# Split only between complete seed records. Concatenation preserves seed order.
set -euo pipefail
exe=$(realpath "$1")
threads=${SLURM_CPUS_PER_TASK:-1}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
test "$(head -1 seeds.csv)" = panel,seed
tail -n +2 seeds.csv | split -d -a 5 -l 32 - "$tmp/part"
printf '%s\0' "$tmp"/part* | xargs -0 -P "$threads" -n1 bash -ec '"$0" <"$1" >"$1.bin"' "$exe"
cat "$tmp"/part*.bin >fresh
test "$(stat -c %s fresh)" -eq "$((648*($(wc -l <seeds.csv)-1)))"
