#!/usr/bin/env bash
# Stage native dependencies for Madaros run-pass tests, including on hosts
# which build the shared objects before dispatching to a compiler-free worker.
set -euo pipefail
cd "$(dirname "$0")/../.."
dest=${1:?expected absolute output directory}
shift
[[ "$dest" == /* ]]
mkdir -p "$dest"
for group in "$@"; do
    case "$group" in
        dynlink)
            for probe in kl14b kl14c; do
                "${CC:-cc}" -shared -fPIC -O0 "tests/fixtures/$probe/${probe}_probe.c" \
                    -o "$dest/lib${probe}_probe.so"
            done
            for probe in a b align dl; do
                "${CC:-cc}" -shared -fPIC -O0 "tests/fixtures/kl14d/lib_$probe.c" \
                    -o "$dest/libkl14d_$probe.so"
            done
            ;;
        platform)
            "${CXX:-g++}" -std=c++23 -O2 -shared -fPIC -pthread runtime/stdlib_platform.cpp \
                -o "$dest/libstdlib_platform.so"
            ;;
        *) echo "unknown fixture group $group" >&2; exit 2 ;;
    esac
done
