#!/bin/bash
set -euo pipefail
exe=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
test "$(stat -c %s expected)" = 6987200
split -d -a 5 -b 10240 expected "$tmp/part"
printf '%s\0' "$tmp"/part* | xargs -0 -P "${SLURM_CPUS_PER_TASK:-1}" -n1 bash -ec '"$0" <"$1" >"$1.bin"' "$exe"
cat "$tmp"/part*.bin >inputs
test "$(stat -c %s inputs)" = 13974400
