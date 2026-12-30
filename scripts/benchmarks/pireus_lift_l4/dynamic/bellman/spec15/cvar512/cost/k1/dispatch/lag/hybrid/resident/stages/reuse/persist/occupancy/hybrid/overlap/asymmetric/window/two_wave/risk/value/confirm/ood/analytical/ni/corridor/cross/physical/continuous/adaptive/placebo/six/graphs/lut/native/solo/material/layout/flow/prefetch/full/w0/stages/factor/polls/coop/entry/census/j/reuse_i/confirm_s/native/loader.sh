#!/bin/bash
set -euo pipefail
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp loader {Initial,Final}{16,250}.cubin "$dir"
cd "$dir"
check() {
    actual=$(./loader)
    echo "$actual"
    test "$actual" = "$1"
}
check SS
rm Final16.cubin
check IS
printf 'invalid' >Final250.cubin
check II
rm Initial*.cubin
check XX
