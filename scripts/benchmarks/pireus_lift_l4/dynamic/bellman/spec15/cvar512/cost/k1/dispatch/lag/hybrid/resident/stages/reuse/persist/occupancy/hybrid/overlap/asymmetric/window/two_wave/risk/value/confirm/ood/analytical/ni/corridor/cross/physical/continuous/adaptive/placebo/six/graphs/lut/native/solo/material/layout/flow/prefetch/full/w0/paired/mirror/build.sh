#!/bin/bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$x" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH=$root/stdlib
ulimit -s unlimited
bash "$x/../build.sh" "$1"
patch --fuzz=0 -o mirror.sio paired.sio <"$x/mirror.patch"
"$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/mirror.sio" "$PWD/mirror" >mirror.log 2>&1
chmod +x mirror
sha256sum history mirror policy.cubin >mirror.sha
