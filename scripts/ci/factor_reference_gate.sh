#!/usr/bin/env bash
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/factor-reference.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

"${CXX:-c++}" -std=c++23 -O2 -Wall -Wextra -Werror \
  tests/oracles/factor/factor_twin.cpp -o "$tmp/factor_twin"
"$tmp/factor_twin" > "$tmp/twin.out"

./bin/souc run tests/run-pass/factor_stdlib.sio > "$tmp/sounio.out" 2> "$tmp/sounio.err"
grep -q '^FACTOR_STDLIB_OK$' "$tmp/sounio.out"

grep -E '^(COV|FIVE_VAR|FOLD_VAR|MOVE_COV|POP_COV|AFF_VAR|AFF_COV) ' \
  "$tmp/sounio.out" > "$tmp/sounio.bits"
diff -u "$tmp/twin.out" "$tmp/sounio.bits"
echo "FACTOR_REFERENCE_GATE_OK"
