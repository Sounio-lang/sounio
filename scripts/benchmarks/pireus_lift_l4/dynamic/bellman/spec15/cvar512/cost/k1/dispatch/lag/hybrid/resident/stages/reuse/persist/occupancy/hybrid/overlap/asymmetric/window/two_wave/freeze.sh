#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
sha256sum -c "$p/base.sha"
patch -s "$p/../window.cpp" -o waves.cpp < "$p/waves.patch"
g++ -O3 -std=c++17 -static-libstdc++ -static-libgcc -I. -I"$NVIDIA/include" waves.cpp -ldl -o waves
sha256sum waves $(awk '$2~/cubin$|^policy$|^inputs$|^expected$/{print $2}' "$p/base.sha") >waves.sha
sha256sum waves.sha generateNew >frozen.sha
(cd "$p"; sha256sum ../window.cpp waves.patch freeze.sh panels.sh run.sh base.sha) >protocol.sha
