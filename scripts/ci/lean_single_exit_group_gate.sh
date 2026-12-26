#!/usr/bin/env bash
# Exercise the same blocked-pthread fixture as madaros_exit_group_thread_gate.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
compiler=${1:?provide the fixed-point lean_single ELF}
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"${CXX:-c++}" -std=c++23 -Wall -Wextra -Werror -O2 -shared -fPIC -pthread \
    tests/native-v2/exit_group_thread_probe.cpp -o "$work/libexit_group_probe.so"
timeout 120 "$compiler" tests/native-v2/exit_group_thread_return.sio "$work/probe" >"$work/build.log" 2>&1 || {
    cat "$work/build.log" >&2
    exit 1
}
chmod +x "$work/probe"
rc=0
LD_LIBRARY_PATH="$work${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" timeout -k 2s 5s "$work/probe" >"$work/run.log" || rc=$?
cat "$work/run.log"
printf 'lean_single thread probe returned %s (expected 37)\n' "$rc"
grep -qx THREAD_READY_RETURN_37 "$work/run.log"
[[ "$rc" == 37 ]]
