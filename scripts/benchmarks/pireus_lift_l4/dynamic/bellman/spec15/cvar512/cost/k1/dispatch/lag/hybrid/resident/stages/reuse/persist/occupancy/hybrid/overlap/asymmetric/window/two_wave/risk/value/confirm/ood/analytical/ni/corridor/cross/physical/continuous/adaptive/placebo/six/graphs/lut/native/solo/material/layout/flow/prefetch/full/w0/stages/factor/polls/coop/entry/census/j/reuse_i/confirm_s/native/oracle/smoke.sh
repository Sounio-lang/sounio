#!/bin/bash
# Fast checks on the target host before the full five-panel pass.
set -euo pipefail
bin=$(realpath "$1")
frozen=$(realpath "$2")
panel=$(realpath "$3")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
sed -n '2,4p' "$panel/seeds.csv" | "$bin/generate" >fresh
head -c 1944 "$panel/fresh" | cmp - fresh
head -c 960 "$frozen/expected" | "$bin/control" >inputs
head -c 1920 "$frozen/inputs" | cmp - inputs
reject() {
    local status=0
    "$@" >/dev/null || status=$?
    [[ $status == "$want" ]] || { echo "$1 returned $status, expected $want" >&2; exit 1; }
}
want=1
reject "$bin/control" < <(head -c 319 "$frozen/expected")
reject "$bin/bank" </dev/null
want=2
reject "$bin/maps" <<<5
reject "$bin/generate" <<<"1500,0"
reject bash "$bin/verify.sh" "$bin" "$bin/control"
echo PASS
