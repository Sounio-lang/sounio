#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
lean_out=$(mktemp)
twin_out=$(mktemp)
binary=$(mktemp)
trap 'rm -f "$lean_out" "$twin_out" "$binary"' EXIT

c++ -std=c++23 -O3 -fno-fast-math -ffp-contract=off -frounding-math -pthread \
  "$root_dir/tests/oracles/det_exp/exp_twin.cpp" -o "$binary"
"$binary" --sample >"$twin_out"
(cd "$root_dir/formal/lean4" && lake env lean "$root_dir/tests/oracles/det_exp/exp_sample.lean") >"$lean_out"
cmp -s "$lean_out" "$twin_out"
echo "DET_EXP_SAMPLE_COMPARE_PASS"
