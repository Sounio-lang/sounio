#!/bin/bash
# Run in an empty directory with a frozen confirm_s build as argument.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
export SOUNIO_STDLIB_PATH="$root/stdlib"
ulimit -s unlimited
cp "$1/confirm.sio" "$root/benchmarks/gpu/gp2_w0_l4.sio" .
python3 "$here/host.py" --startd "${2:-auto}"
cp "$here/loader.sio" .
for host in deploy mirror loader; do
    "$root/bin/madaros-linux-x86_64" --native-v2-compile "$PWD/$host.sio" "$PWD/$host" >"$host.log" 2>&1
    chmod +x "$host"
done
