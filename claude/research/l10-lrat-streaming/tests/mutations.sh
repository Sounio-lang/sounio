#!/usr/bin/env bash
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '3 0 1 2 0\n4 1 -2 0 1 2 0\n' > "$tmp/proof"
for seed in {0..11}; do
    "$1" "$tmp/proof" "$tmp/m$seed" "$seed"
    ! cmp -s "$tmp/proof" "$tmp/m$seed" || exit 1
done
! cmp -s "$tmp/m4" "$tmp/m10" || exit 1
! cmp -s "$tmp/m5" "$tmp/m11" || exit 1
grep -Eq '^4 (-1 -2|1 2) 0 1 2 0$' "$tmp/m2"
