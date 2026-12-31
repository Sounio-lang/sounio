#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
case ${1:-x86_64} in
    x86_64) cc=$root/bin/madaros-linux-x86_64; target=() ;;
    aarch64) cc=${MADAROS_BIN:?Use the compiler from build_arm.sh}; target=(--target aarch64-linux) ;;
    *) exit 2 ;;
esac
for name in generate control bank maps;do
    {
        cat "$here/common.sio" "$here/stimulus.sio"
        echo
        cat "$here/$name.sio"
    } >"$name.combined.sio"
    if [[ ${1:-x86_64} == aarch64 ]]; then
        sed -i 's/syscall6(0,/syscall6(63,/;s/syscall6(1,/syscall6(64,/' "$name.combined.sio"
    fi
    "$cc" --native-v2-compile "$PWD/$name.combined.sio" "$PWD/$name" "${target[@]}" >"$name.log" 2>&1 || { tail -20 "$name.log";exit 1; }
    chmod +x "$name"
done
cp "$here"/{control,generate,run,verify,prepare}.sh "$here"/{inputs,panels}.sha .
sha256sum "$cc" *.combined.sio generate control bank maps >build.sha
