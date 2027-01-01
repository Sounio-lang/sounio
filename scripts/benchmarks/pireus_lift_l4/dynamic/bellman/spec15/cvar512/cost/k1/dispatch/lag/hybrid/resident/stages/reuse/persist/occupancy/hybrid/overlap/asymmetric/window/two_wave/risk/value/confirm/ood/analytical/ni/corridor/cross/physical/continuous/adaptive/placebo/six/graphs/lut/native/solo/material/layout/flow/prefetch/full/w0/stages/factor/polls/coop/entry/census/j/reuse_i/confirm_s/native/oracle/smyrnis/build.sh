#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
o=$(realpath "$d/..")
root=$(git -C "$d" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
target=()
cc=$root/bin/madaros-linux-x86_64
if [[ $1 == arm ]];then cc=${MADAROS_BIN:?};target=(--target aarch64-linux);fi
for name in maps bank score bold generate;do
    {
        cat "$o/common.sio"
        case $name in
            generate) sed 's/read_i64(work+80,25)!=3 || //' "$o/stimulus.sio";cat "$o/generate.sio";;
            bank) cat "$o/stimulus.sio";sed 's/if read_i64(dst,15)!=288/if read_i64(dst,15)!=288 \&\& (phase==0 || read_i64(dst,15)!=16)/' "$o/bank.sio";;
            maps) sed '/shuffle(rng,hot/,$d;/var nh:/,/^    if nh<192/d;s/n<=192/n<=0/' "$o/maps.sio";cat "$d/cycle.sio";;
            *) cat "$d/$name.sio";;
        esac
    } >"$name.sio"
    if [[ $1 == arm ]];then sed -i 's/syscall6(0,/syscall6(63,/;s/syscall6(1,/syscall6(64,/' "$name.sio";fi
    "$cc" --native-v2-compile "$PWD/$name.sio" "$PWD/$name" "${target[@]}" >"$name.log" 2>&1 || { tail "$name.log";exit 1; }
    chmod +x "$name"
done
sha256sum *.sio maps bank score bold generate >build.sha
