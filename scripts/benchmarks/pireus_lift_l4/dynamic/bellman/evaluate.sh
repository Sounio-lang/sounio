#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=32 OMP_WAIT_POLICY=passive
sha256sum host oracle panel *.ptx
./panel 52 59 1 >test.csv 2>states
sha256sum -c hash
cp test.csv all.csv
for age in {10..16}; do echo "counterfactual 0 $((age+63))" >>arms; done
while read -r name id probe; do
    echo CASE "$name" "$id" "$probe"
    cp "$name.ptx" dyn.ptx
    sha256sum dyn.ptx
    ./oracle "$id" "$probe" <states | ./host
    sha256sum scores
    cat scores >>all.csv
done <arms
echo ARCHIVE
gzip -c all.csv |base64
