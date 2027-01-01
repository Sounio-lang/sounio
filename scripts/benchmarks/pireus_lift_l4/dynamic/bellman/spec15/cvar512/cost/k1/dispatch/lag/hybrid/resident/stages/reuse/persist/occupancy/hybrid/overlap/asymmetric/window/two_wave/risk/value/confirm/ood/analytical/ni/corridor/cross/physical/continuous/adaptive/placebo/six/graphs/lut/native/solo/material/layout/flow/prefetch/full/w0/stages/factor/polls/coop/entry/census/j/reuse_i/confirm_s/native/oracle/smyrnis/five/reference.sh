#!/bin/bash
set -euo pipefail
d=$(dirname "$(realpath "$0")")
o=$(realpath "$d/../..")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
sed 's/held>=131072\*variance/held>=(if read_i64(state,15)==16 { read_i64(state,408) } else { 131072 })*variance/' "$o/common.sio" >check.sio
cat "$o/stimulus.sio" >>check.sio
sed -e "/^fn main()/,\$d" -e "s/zero_words(tr,280)/zero_words(tr,279)/" "$o/bank.sio" >>check.sio
cat "$d/check.sio" >>check.sio
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/check.sio" "$PWD/check" >check.log 2>&1
chmod +x check
./check <cases >cal.cpu 3>fixed.cpu
