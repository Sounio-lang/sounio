#!/bin/bash
# Run in private scratch with the native binaries and local S4 derivatives.
set -euo pipefail
umask 077
d=$(cd "$(dirname "$0")" && pwd)
bin=$(realpath "$1")
ds=$(realpath "$2")
mkdir -p data
(cd data;python3 "$d/roi.py" "$ds" >provenance; "$bin/bold" <bold.raw >fresh)
for c in {0..4};do
    mkdir -p "novel/$c" "bold/$c" "x/$c"
    cp data/fresh "bold/$c/"
    first=$((7471104+1900*1048576+c*4096))
    { echo panel,seed; seq "$first" "$((first+4095))" |sed 's/^/1900,/'; } >"x/$c/seeds.csv"
    (cd "x/$c"; bash "$d/../generate.sh" "$bin/generate")
    cp "x/$c/fresh" "novel/$c/"
done
